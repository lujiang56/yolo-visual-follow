# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license
"""Self-contained drawing utilities (Annotator / colors / save_one_box).

Originally provided by the ``ultralytics`` package, which YOLOv5 imports at runtime.
The inference application in this repository must run without that 1 GB dependency,
so the handful of helper classes it actually needs are vendored here.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["Annotator", "colors", "Colors", "save_one_box"]


class Colors:
    """Ultralytics colour palette (RGB) used for class-wise box colours."""

    def __init__(self):
        hexs = (
            "FF3838", "FF9D97", "FF701F", "FFB21D", "CFD231", "48F90A", "92CC17", "3DDB86",
            "1A9334", "00D4BB", "2C99A8", "00C2FF", "344593", "6473FF", "0018EC", "8438FF",
            "520085", "CB38FF", "FF95C8", "FF37C7",
        )
        self.palette = [self.hex2rgb(f"#{c}") for c in hexs]
        self.n = len(self.palette)

    @staticmethod
    def hex2rgb(h: str):
        """Convert #RRGGBB to an (R, G, B) tuple."""
        h = h.lstrip("#")
        return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))

    def __call__(self, i, bgr=False):
        """Return the colour for class index ``i`` (wraps around the palette)."""
        c = self.palette[int(i) % self.n]
        return (c[2], c[1], c[0]) if bgr else c


colors = Colors()  # callable: colours(3) -> (r, g, b)


_FONT_CANDIDATES = (
    "C:/Windows/Fonts/msyh.ttc",  # Microsoft YaHei (CJK)
    "C:/Windows/Fonts/msyhbd.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


def _find_font(preferred: str | None = None):
    """Return the first existing font path, or None when nothing is available."""
    candidates = []
    if preferred:
        p = Path(preferred)
        if p.is_absolute() and p.exists():
            return str(p)
        for root in (Path("C:/Windows/Fonts"), Path.cwd()):
            if (root / preferred).exists():
                return str(root / preferred)
    candidates.extend(_FONT_CANDIDATES)
    for c in candidates:
        if Path(c).exists():
            return c
    return None


def _is_ascii(text: str) -> bool:
    try:
        text.encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


class Annotator:
    """Draw boxes / text on images (numpy BGR array or PIL image).

    Supports both a fast OpenCV backend and a PIL backend (needed for CJK labels).
    """

    def __init__(self, im, line_width=None, font_size=None, font="Arial.ttf", pil=False, example="abc"):
        assert isinstance(im, np.ndarray) or isinstance(im, Image.Image), f"Unsupported image type: {type(im)}"
        # Use PIL when explicitly requested or when non-ASCII labels are expected.
        self.pil = pil or not _is_ascii(example)
        if self.pil:
            self.im = im if isinstance(im, Image.Image) else Image.fromarray(im[..., ::-1])
            self.draw = ImageDraw.Draw(self.im)
            path = _find_font(font)
            size = font_size or max(round(sum(self.im.size) / 2 * 0.035), 12)
            try:
                self.font = ImageFont.truetype(path, size) if path else ImageFont.load_default()
            except OSError:
                self.font = ImageFont.load_default()
            self.fs = size
        else:
            self.im = im
            h, w = im.shape[:2]
            self.lw = line_width or max(round(sum(im.shape) / 2 * 0.003), 2)
            self.fs = font_size or max(self.lw, 12)
            self.font = cv2.FONT_HERSHEY_SIMPLEX
            self.tf = max(self.lw - 1, 1)  # font thickness

    # ------------------------------------------------------------------ #
    # primitives
    # ------------------------------------------------------------------ #
    def box_label(self, box, label="", color=(128, 128, 128), txt_color=(255, 255, 255)):
        """Draw one bounding box with an optional filled label above it."""
        if isinstance(box, np.ndarray) or isinstance(box, list):
            box = [int(round(float(v))) for v in box[:4]]
        else:
            box = [int(round(float(v))) for v in box]
        if self.pil:
            self.draw.rectangle(box, width=self.lw, outline=color)
            if label:
                w, h = self.font.getsize(label) if hasattr(self.font, "getsize") else self.draw.textbbox((0, 0), label, font=self.font)[2:]
                outside = box[1] - h >= 0
                self.draw.rectangle(
                    (box[0], box[1] - h if outside else box[1], box[0] + w + 1, box[1] + 1 if outside else box[1] + h + 1),
                    fill=color,
                )
                self.draw.text((box[0], box[1] - h if outside else box[1]), label, fill=txt_color, font=self.font)
        else:
            p1, p2 = (box[0], box[1]), (box[2], box[3])
            cv2.rectangle(self.im, p1, p2, color, thickness=self.lw, lineType=cv2.LINE_AA)
            if label:
                tf = max(self.lw - 1, 1)
                w, h = cv2.getTextSize(label, 0, fontScale=self.lw / 3, thickness=tf)[0]
                outside = p1[1] - h >= 3
                p2 = p1[0] + w, p1[1] - h - 3 if outside else p1[1] + h + 3
                cv2.rectangle(self.im, p1, p2, color, -1, cv2.LINE_AA)
                cv2.putText(
                    self.im, label, (p1[0], p1[1] - 2 if outside else p1[1] + h + 2),
                    0, self.lw / 3, txt_color, thickness=tf, lineType=cv2.LINE_AA,
                )

    def rectangle(self, xy, fill=None, outline=None, width=1):
        """Draw a rectangle (used by the mosaic/dataset visualiser)."""
        if self.pil:
            self.draw.rectangle(xy, fill, outline, width)
        else:
            cv2.rectangle(self.im, (int(xy[0]), int(xy[1])), (int(xy[2]), int(xy[3])), outline or fill, width)

    def text(self, xy, text, txt_color=(255, 255, 255), anchor="top", box_style=False):
        """Draw text at ``xy`` without a background box."""
        if self.pil:
            if anchor == "bottom":
                xy = (xy[0], xy[1] - self.fs)
            self.draw.text(xy, text, fill=txt_color, font=self.font)
        else:
            cv2.putText(self.im, text, (int(xy[0]), int(xy[1])), self.font, self.lw / 3, txt_color,
                        thickness=self.tf, lineType=cv2.LINE_AA)

    def circle(self, xy, radius, color=(128, 128, 128), thickness=2):
        """Draw a circle."""
        center = (int(xy[0]), int(xy[1]))
        if self.pil:
            self.draw.ellipse((center[0] - radius, center[1] - radius, center[0] + radius, center[1] + radius),
                              outline=color, width=thickness)
        else:
            cv2.circle(self.im, center, radius, color, thickness=thickness, lineType=cv2.LINE_AA)

    def kpt_label(self, kpts, label="", color=(128, 128, 128), kpt_line=True, conf_thres=0.25, step=3):
        """Draw keypoints (skip when not needed)."""
        n = len(kpts) // step
        for i in range(n):
            conf = kpts[step * i + 2]
            if conf < conf_thres:
                continue
            x, y = kpts[step * i], kpts[step * i + 1]
            self.circle((x, y), radius=3, color=color, thickness=-1)

    # ------------------------------------------------------------------ #
    def result(self):
        """Return the annotated image (BGR numpy array)."""
        return np.asarray(self.im)[..., ::-1] if self.pil else self.im


def save_one_box(xyxy, im, file=Path("im.jpg"), gain=1.02, pad=10, square=False, BGR=False, save=True):
    """Crop one box from ``im`` with some padding and optionally save it to ``file``."""
    xyxy = np.array(xyxy, dtype=np.float32).reshape(-1, 4)[0]
    if square:
        b = xyxy
        h, w = b[3] - b[1], b[2] - b[0]
        c = max(h, w) / 2
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        b = np.array([cx - c, cy - c, cx + c, cy + c])
    else:
        b = xyxy
        h, w = b[3] - b[1], b[2] - b[0]
        b = np.array([b[0] - w * (gain - 1) / 2, b[1] - h * (gain - 1) / 2,
                      b[2] + w * (gain - 1) / 2, b[3] + h * (gain - 1) / 2])
    H, W = im.shape[:2]
    b = b + np.array([-pad, -pad, pad, pad])
    b = b.astype(int)
    b[0::2] = b[0::2].clip(0, W - 1)
    b[1::2] = b[1::2].clip(0, H - 1)
    crop = im[b[1] : b[3], b[0] : b[2]]
    if save:
        file = Path(file)
        file.parent.mkdir(parents=True, exist_ok=True)
        (cv2.imwrite(str(file), crop) if BGR else Image.fromarray(crop).save(file))
    return crop
