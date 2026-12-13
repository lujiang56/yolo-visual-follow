"""Lightweight OpenCV overlay for the live preview window / recording."""
from __future__ import annotations

import cv2
import numpy as np

_GREEN = (60, 220, 60)
_RED = (60, 60, 235)
_YELLOW = (40, 210, 240)
_GREY = (170, 170, 170)


def to_bgr(frame_bgra: np.ndarray) -> np.ndarray:
    """Return a writable BGR copy of an mss BGRA frame.

    ``mss`` hands out frames backed by a read-only ``bytes`` buffer, so drawing
    on a view of it raises; a single ``copy`` of the three colour channels is
    the cheapest way to get a writable image.
    """
    return frame_bgra[:, :, :3].copy()


def draw(
    frame_bgra: np.ndarray,
    detections,
    target=None,
    fps: float = 0.0,
    latency_ms: float = 0.0,
    active: bool = False,
    dry_run: bool = False,
    names=None,
) -> np.ndarray:
    """Render boxes, the aim point and a small HUD; returns a BGR image."""
    im = to_bgr(frame_bgra)
    h, w = im.shape[:2]
    cx, cy = w // 2, h // 2

    for det in detections:
        is_target = det is target
        colour = _RED if is_target else _GREEN
        p1 = (int(det.x1), int(det.y1))
        p2 = (int(det.x2), int(det.y2))
        cv2.rectangle(im, p1, p2, colour, 2 if is_target else 1)
        label = f"{det.conf:.2f}"
        if names is not None and isinstance(names, dict) and det.cls in names:
            label = f"{names[det.cls]} {label}"
        cv2.putText(im, label, (p1[0], max(12, p1[1] - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, 1, cv2.LINE_AA)
        if is_target:
            ax, ay = det.center
            cv2.circle(im, (int(ax), int(ay)), 3, _YELLOW, -1)

    # crosshair + FOV centre marker
    cv2.line(im, (cx - 12, cy), (cx + 12, cy), _YELLOW, 1)
    cv2.line(im, (cx, cy - 12), (cx, cy + 12), _YELLOW, 1)

    status = "ACTIVE" if active else "idle"
    if dry_run:
        status += " (dry-run)"
    hud = f"{fps:5.1f} FPS  {latency_ms:5.1f} ms  {len(detections)} obj  {status}"
    cv2.rectangle(im, (0, 0), (w, 26), (20, 20, 20), -1)
    cv2.putText(im, hud, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, _GREY, 1, cv2.LINE_AA)
    return im
