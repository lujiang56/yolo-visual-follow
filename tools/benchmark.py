"""Latency benchmark: original (baseline) pipeline vs the refactored one.

Run it with a folder of images (PNG/JPG) or without a folder to use randomly
generated frames::

    python tools/benchmark.py --source ../pic --iters 20
    python tools/benchmark.py --iters 30 --json benchmarks/result.json

It reports, per iteration: preprocessing, forward pass, NMS, and total; plus an
agreement check (IoU of the boxes found by both pipelines) so that speed gains
are not bought with accuracy.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Config  # noqa: E402
from app.detector import Detector  # noqa: E402
from models.common import DetectMultiBackend  # noqa: E402
from utils.general import non_max_suppression, scale_boxes  # noqa: E402


def load_frames(source: Path | None, count: int, size: int) -> list[np.ndarray]:
    """Return ``count`` BGRA frames (center square crop of real images or noise)."""
    frames: list[np.ndarray] = []
    if source and source.exists():
        paths = sorted(p for p in source.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})
    else:
        paths = []
    for i in range(count):
        if paths:
            # np.fromfile + imdecode so that non-ASCII (e.g. Chinese) paths work
            raw = np.fromfile(str(paths[i % len(paths)]), dtype=np.uint8)
            img = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"cannot decode image: {paths[i % len(paths)]}")
            h, w = img.shape[:2]
            side = min(size, h, w)
            y0, x0 = (h - side) // 2, (w - side) // 2
            crop = img[y0 : y0 + side, x0 : x0 + side]
            bgra = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
        else:
            rng = np.random.default_rng(i)
            bgra = rng.integers(0, 255, (size, size, 4), dtype=np.uint8)
        frames.append(bgra)
    return frames


def baseline_preprocess(frame_bgra: np.ndarray, device: torch.device, imgsz: int = 640) -> torch.Tensor:
    """Exactly what ``test1.py`` used to do (kept for a fair comparison)."""
    img = np.array(frame_bgra)
    img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    im = cv2.resize(img_bgr, (imgsz, imgsz))
    im = torch.from_numpy(im.transpose((2, 0, 1))[::-1].copy()).to(device).float() / 255
    return im[None] if len(im.shape) == 3 else im


def run_baseline(model, frames, cfg: Config, device: torch.device) -> dict:
    """Time the original pipeline, return timings and boxes."""
    pre_t, fwd_t, nms_t = [], [], []
    boxes = []
    with torch.inference_mode():
        for frame in frames:
            t0 = time.perf_counter()
            im = baseline_preprocess(frame, device, cfg.imgsz)
            t1 = time.perf_counter()
            pred = model(im)
            t2 = time.perf_counter()
            pred = non_max_suppression(pred, cfg.conf, cfg.iou, max_det=cfg.max_det)
            t3 = time.perf_counter()
            pre_t.append((t1 - t0) * 1e3)
            fwd_t.append((t2 - t1) * 1e3)
            nms_t.append((t3 - t2) * 1e3)
            det = pred[0]
            if len(det):
                det[:, :4] = scale_boxes(im.shape[2:], det[:, :4], frame.shape[:2]).round()
                boxes.append(det[:, :4].cpu().numpy())
            else:
                boxes.append(np.zeros((0, 4)))
    return {"pre": pre_t, "fwd": fwd_t, "nms": nms_t, "boxes": boxes}


def run_optimized(det: Detector, frames) -> dict:
    """Time the refactored pipeline through :class:`app.detector.Detector`."""
    pre_t, fwd_t, nms_t = [], [], []
    boxes = []
    for frame in frames:
        dets = det.detect(frame)
        pre_t.append(det.pre_ms)
        fwd_t.append(det.infer_ms)
        nms_t.append(det.nms_ms)
        boxes.append(
            np.array([[d.x1, d.y1, d.x2, d.y2] for d in dets], dtype=np.float32) if dets else np.zeros((0, 4), np.float32)
        )
    return {"pre": pre_t, "fwd": fwd_t, "nms": nms_t, "boxes": boxes}


def mean(xs) -> float:
    return float(np.mean(xs)) if len(xs) else 0.0


def match_iou(a: np.ndarray, b: np.ndarray) -> float:
    """Mean best-IoU of the boxes produced by both pipelines."""
    if len(a) == 0 and len(b) == 0:
        return 1.0
    if len(a) == 0 or len(b) == 0:
        return 0.0
    ious = []
    for box in a:
        x1 = np.maximum(box[0], b[:, 0])
        y1 = np.maximum(box[1], b[:, 1])
        x2 = np.minimum(box[2], b[:, 2])
        y2 = np.minimum(box[3], b[:, 3])
        inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        area_a = (box[2] - box[0]) * (box[3] - box[1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        union = area_a + area_b - inter
        ious.append(float(np.max(inter / np.maximum(union, 1e-9))))
    return float(np.mean(ious))


def measure_cpu_util(det: Detector, frames: list[np.ndarray], idle_iters: int = 80) -> dict:
    """Fraction of one CPU core consumed while aiming vs while idle."""
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    for i in range(min(10, len(frames))):
        det.detect(frames[i])
    active = (time.process_time() - t_cpu) / max(time.perf_counter() - t_wall, 1e-9)

    time.sleep(0.5)  # let torch's intra-op threads go back to sleep
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    for _ in range(idle_iters):
        time.sleep(0.008)
    wall = max(time.perf_counter() - t_wall, 1e-9)
    idle = (time.process_time() - t_cpu) / wall
    return {"active": active, "idle": idle}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, default=None, help="folder with test images")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.40)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    cfg = Config(imgsz=args.imgsz, conf=args.conf, iou=args.iou, device=args.device, show=False, dry_run=True)
    frames = load_frames(args.source, args.iters, args.imgsz)

    device = torch.device("cpu") if args.device == "auto" and not torch.cuda.is_available() else (
        torch.device("cuda:0") if args.device == "auto" else torch.device(args.device)
    )
    model = DetectMultiBackend(str(cfg.model), device=device)

    det = Detector(cfg)
    det.warmup()

    # warm the baseline too
    warm = frames[:3]
    run_baseline(model, warm, cfg, device)

    base = run_baseline(model, frames, cfg, device)
    opt = run_optimized(det, frames)

    k = min(len(base["boxes"]), len(opt["boxes"]))
    ious = [match_iou(base["boxes"][i], opt["boxes"][i]) for i in range(k)]
    n_base = sum(len(b) for b in base["boxes"])
    n_opt = sum(len(b) for b in opt["boxes"])
    cpu = measure_cpu_util(det, frames)

    result = {
        "device": str(device),
        "frames": len(frames),
        "baseline": {k2: mean(base[k2]) for k2 in ("pre", "fwd", "nms")},
        "optimized": {k2: mean(opt[k2]) for k2 in ("pre", "fwd", "nms")},
        "agreement_iou_mean": mean(ious),
        "boxes_baseline": n_base,
        "boxes_optimized": n_opt,
        "cpu_util": cpu,
    }
    result["baseline"]["total"] = sum(result["baseline"][x] for x in ("pre", "fwd", "nms"))
    result["optimized"]["total"] = sum(result["optimized"][x] for x in ("pre", "fwd", "nms"))
    result["speedup_total"] = result["baseline"]["total"] / max(result["optimized"]["total"], 1e-9)
    result["speedup_pre"] = result["baseline"]["pre"] / max(result["optimized"]["pre"], 1e-9)

    header = f"{'stage':<16}{'baseline (ms)':>14}{'optimized (ms)':>16}{'speedup':>10}"
    print(header)
    print("-" * len(header))
    for stage in ("pre", "fwd", "nms", "total"):
        b, o = result["baseline"][stage], result["optimized"][stage]
        print(f"{stage:<16}{b:>14.2f}{o:>16.2f}{b / max(o, 1e-9):>9.2f}x")
    print(f"\nframes={len(frames)} device={device} detections baseline/optimized={n_base}/{n_opt}")
    print(f"box agreement (mean best IoU) = {result['agreement_iou_mean']:.4f}")
    print(f"CPU core usage: aiming={cpu['active'] * 100:.0f}%  idle={cpu['idle'] * 100:.1f}%")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"json written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
