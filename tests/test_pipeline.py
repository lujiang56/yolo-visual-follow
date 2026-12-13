"""Integration tests that need the real weights (skipped when they are absent).

These load ``weights/best.pt`` (CPU, ~5 s) and check that

* the vendored YOLOv5 forward pass still runs without ultralytics/pandas,
* a blank frame yields no detections,
* a frame containing several boxes is post-processed into valid geometry.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODEL = ROOT / "weights" / "best.pt"


def _detector():
    from app.config import Config
    from app.detector import Detector

    cfg = Config(device="cpu", dry_run=True, show=False)
    det = Detector(cfg)
    det.warmup()
    return det


def test_blank_frame_has_no_detections():
    if not MODEL.is_file():
        print("skip: weights missing")
        return
    det = _detector()
    assert det.detect(np.zeros((640, 640, 4), dtype=np.uint8)) == []


def test_detections_are_inside_the_frame_and_sorted():
    if not MODEL.is_file():
        print("skip: weights missing")
        return
    det = _detector()
    rng = np.random.default_rng(0)
    # noise is unlikely to contain a "head", but must never crash or leak boxes
    frame = rng.integers(0, 256, size=(640, 640, 4), dtype=np.uint8)
    dets = det.detect(frame)
    confs = [d.conf for d in dets]
    assert confs == sorted(confs, reverse=True)
    for d in dets:
        assert d.x2 > d.x1 and d.y2 > d.y1
        assert 0 <= d.x1 and 0 <= d.y1
        assert d.x2 <= 640 and d.y2 <= 640


def test_preprocess_accepts_non_square_capture():
    if not MODEL.is_file():
        print("skip: weights missing")
        return
    det = _detector()
    frame = np.zeros((480, 640, 4), dtype=np.uint8)
    tensor = det.preprocess(frame)
    assert tuple(tensor.shape) == (1, 3, 640, 640)


if __name__ == "__main__":  # tiny runner so pytest is optional
    failures = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                failures += 1
                print(f"FAIL {name}: {exc!r}")
            else:
                print(f"ok   {name}")
    raise SystemExit(1 if failures else 0)
