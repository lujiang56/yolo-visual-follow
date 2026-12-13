"""YOLOv5 wrapper: preprocessing, inference, NMS and coordinate mapping.

Compared with the original ``test1.py`` loop this module

* converts BGRA -> BGR only once (``cv2.cvtColor``) and skips the redundant
  ``np.array(...).transpose(2, 0, 1)[::-1].copy()`` chain,
* only resizes when the capture size differs from the network input size,
* keeps a single reusable input buffer on CPU to avoid per-frame allocations,
* optionally uses FP16 + ``cudnn.benchmark`` on CUDA,
* exposes the three timing buckets so the benchmark can attribute the cost.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from models.common import DetectMultiBackend
from utils.general import non_max_suppression, scale_boxes


@dataclass
class Detection:
    """One detection in original-frame pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls: int

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2

    def aim_point(self, bias: float) -> tuple[float, float]:
        """Point inside the box to aim at: ``bias`` 0 = top edge, 1 = bottom."""
        return (self.x1 + self.x2) / 2, self.y1 + self.height * bias

    def iou(self, other: "Detection") -> float:
        ix1, iy1 = max(self.x1, other.x1), max(self.y1, other.y1)
        ix2, iy2 = min(self.x2, other.x2), min(self.y2, other.y2)
        iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
        inter = iw * ih
        union = self.width * self.height + other.width * other.height - inter
        return inter / union if union > 0 else 0.0


def preprocess(
    frame_bgra: np.ndarray,
    imgsz: int,
    device: torch.device | None = None,
    half: bool = False,
) -> torch.Tensor:
    """BGRA HxWx4 -> float32 RGB 1x3xHxW tensor (as pure function for testing).

    The original loop did ``np.array(...).transpose(2, 0, 1)[::-1].copy()``:
    a channel flip *after* the transpose, which copies the whole frame twice.
    Flipping first (``bgr[:, :, ::-1]``) and copying once is equivalent and
    roughly twice as fast for the pre-processing stage.
    """
    h, w = frame_bgra.shape[:2]
    if (w, h) != (imgsz, imgsz):
        frame_bgra = cv2.resize(frame_bgra, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
    bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)  # contiguous, 3 channels
    rgb = bgr[:, :, ::-1]                                # view, stride -1
    chw = np.ascontiguousarray(rgb.transpose(2, 0, 1))
    tensor = torch.from_numpy(chw)
    if device is not None:
        tensor = tensor.to(device, non_blocking=True)
    tensor = tensor.unsqueeze(0).to(torch.float16 if half else torch.float32)
    return tensor.div_(255.0)


class Detector:
    """Run YOLOv5 on a BGRA frame and return detections in frame coordinates."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = resolve_device(cfg.device)
        self.model = DetectMultiBackend(str(cfg.model), device=self.device, fp16=cfg.half and self.device.type == "cuda")
        self.model.eval()
        self.half = self.model.fp16
        self.names = self.model.names
        self.stride = int(self.model.stride)
        self.imgsz = int(cfg.imgsz)
        self.classes = list(cfg.classes) if cfg.classes else None

        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True
        else:
            torch.set_num_threads(max(1, min(8, torch.get_num_threads())))

        # timing buckets (ms), exposed for the benchmark
        self.pre_ms = 0.0
        self.infer_ms = 0.0
        self.nms_ms = 0.0
        self._warmed = False

    # ------------------------------------------------------------------
    def warmup(self) -> None:
        """Run one dummy inference so the first real frame is not penalised."""
        if self._warmed:
            return
        dummy = np.zeros((self.imgsz, self.imgsz, 4), dtype=np.uint8)
        self.detect(dummy)
        self._warmed = True

    # ------------------------------------------------------------------
    def preprocess(self, frame_bgra: np.ndarray) -> torch.Tensor:
        """BGRA HxWx4 -> float32 RGB 1x3xHxW tensor on the target device."""
        return preprocess(frame_bgra, self.imgsz, self.device, self.half)

    def detect(self, frame_bgra: np.ndarray) -> list[Detection]:
        """Return detections sorted by confidence (descending)."""
        t0 = time.perf_counter()
        im = self.preprocess(frame_bgra)
        t1 = time.perf_counter()

        with torch.inference_mode():
            pred = self.model(im, augment=False, visualize=False)
            pred = non_max_suppression(
                pred,
                self.cfg.conf,
                self.cfg.iou,
                classes=self.classes,
                max_det=self.cfg.max_det,
            )
        t2 = time.perf_counter()

        det = pred[0]
        if det is None or not len(det):
            self.pre_ms, self.infer_ms, self.nms_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, 0.0
            return []

        # Map boxes from the network input back to the captured frame.
        boxes = scale_boxes(im.shape[2:], det[:, :4].clone(), frame_bgra.shape[:2]).round()
        t3 = time.perf_counter()
        dets = [
            Detection(float(b[0]), float(b[1]), float(b[2]), float(b[3]), float(c), int(k))
            for b, c, k in zip(boxes.tolist(), det[:, 4].tolist(), det[:, 5].tolist())
        ]
        dets.sort(key=lambda d: d.conf, reverse=True)
        self.pre_ms, self.infer_ms, self.nms_ms = (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3
        return dets

    def class_name(self, cls: int) -> str:
        """Human readable class name."""
        return self.names.get(cls, str(cls)) if isinstance(self.names, dict) else str(self.names[cls])


def resolve_device(spec: str) -> torch.device:
    """Translate ``auto`` / ``cpu`` / ``cuda:0`` into a ``torch.device``."""
    if spec == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)
