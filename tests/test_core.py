"""Unit tests for the pure logic of the visual-follow pipeline.

Run with ``python -m pytest tests -q`` (pytest is optional; the file also works
with ``python tests/test_core.py`` because every test is a plain function).
"""
from __future__ import annotations

import dataclasses
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import Config  # noqa: E402
from app.controller import AimStats, MouseController, TargetSelector  # noqa: E402
from app.detector import Detection  # noqa: E402


def _cfg(**kwargs) -> Config:
    base = Config(dry_run=True, jitter=0.0)
    return dataclasses.replace(base, **kwargs)


# --------------------------------------------------------------------- config
def test_config_rejects_bad_imgsz():
    try:
        Config(imgsz=630)
    except ValueError as exc:
        assert "32" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("imgsz=630 should be rejected")


def test_config_default_model_exists():
    assert Config().model.is_file()


def test_config_rejects_negative_fov():
    try:
        Config(fov=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("fov=0 should be rejected")


# ----------------------------------------------------------------- detection
def test_detection_geometry():
    det = Detection(10.0, 20.0, 30.0, 60.0, 0.9, 0)
    assert det.width == 20.0 and det.height == 40.0
    assert det.center == (20.0, 40.0)
    assert det.aim_point(0.0) == (20.0, 20.0)   # top edge
    assert det.aim_point(0.5) == (20.0, 40.0)   # box centre
    assert det.aim_point(1.0) == (20.0, 60.0)   # bottom edge


def test_detection_iou():
    a = Detection(0, 0, 10, 10, 1.0, 0)
    assert a.iou(a) == 1.0
    assert a.iou(Detection(20, 20, 30, 30, 1.0, 0)) == 0.0
    half = Detection(0, 0, 10, 5, 1.0, 0)  # same box, half height
    assert math.isclose(a.iou(half), 0.5, rel_tol=1e-6)
    assert a.iou(Detection(0, 0, 0, 0, 1.0, 0)) == 0.0  # degenerate box


# ---------------------------------------------------------------- controller
def test_controller_deadzone():
    ctl = MouseController(_cfg(deadzone=1.5))
    assert ctl.step(1.0, 1.0) == (0, 0)  # |offset| = 1.41 < 1.5


def test_controller_accumulates_subpixel_steps():
    ctl = MouseController(_cfg(deadzone=0.0, gain=1.0, near_dist=0.0, max_step=1000))
    total = 0
    for _ in range(5):
        total += ctl.step(0.4, 0.0)[0]
    assert total == 2  # 5 * 0.4 = 2.0 px, never lost to int() truncation


def test_controller_clamps_large_jumps():
    ctl = MouseController(_cfg(deadzone=0.0, gain=1.0, max_step=160, near_dist=0.0))
    assert ctl.step(1000.0, -1000.0) == (160, -160)
    assert ctl.step(1000.0, 0.0) == (160, 0)  # residual was dropped, not replayed


def test_controller_near_damping_slows_down():
    fast = MouseController(_cfg(deadzone=0.0, gain=1.0, near_dist=0.0))
    slow = MouseController(_cfg(deadzone=0.0, gain=1.0, near_dist=100.0, near_damping=0.5))
    assert fast.step(40.0, 0.0)[0] == 40
    assert slow.step(40.0, 0.0)[0] == 20


def test_aim_stats_counts_moves_only():
    stats = AimStats()
    stats.add(0, 0)
    stats.add(3, 4)
    assert stats.frames == 2 and stats.moves == 1
    assert math.isclose(stats.travel, 5.0)


# ------------------------------------------------------------------ selector
def test_selector_picks_nearest_target():
    sel = TargetSelector(_cfg(aim_bias=0.5, lock=False))
    far = Detection(0, 0, 20, 20, 0.9, 0)
    near = Detection(28, 28, 48, 48, 0.5, 0)
    det, dx, dy = sel.select([far, near], 300.0, 300.0)
    assert det is near
    assert math.isclose(dx, 38.0 - 300.0) and math.isclose(dy, 38.0 - 300.0)


def test_selector_lock_keeps_current_target():
    sel = TargetSelector(_cfg(aim_bias=0.5, lock=True, lock_iou=0.30))
    target = Detection(100, 100, 140, 140, 0.8, 0)
    other = Detection(300, 300, 340, 340, 0.9, 0)
    sel.select([target], 500.0, 500.0)
    # a new, slightly shifted box overlaps the locked one -> keep tracking it
    moved = Detection(104, 104, 144, 144, 0.6, 0)
    picked, _, _ = sel.select([other, moved], 500.0, 500.0)
    assert picked is moved


def test_selector_switches_when_target_disappears():
    sel = TargetSelector(_cfg(aim_bias=0.5, lock=True, lock_iou=0.30))
    sel.select([Detection(0, 0, 20, 20, 0.9, 0)], 500.0, 500.0)
    fresh = Detection(400, 400, 440, 440, 0.7, 0)
    picked, _, _ = sel.select([fresh], 500.0, 500.0)
    assert picked is fresh


def test_selector_empty_input_resets():
    sel = TargetSelector(_cfg())
    sel.select([Detection(0, 0, 20, 20, 0.9, 0)], 0.0, 0.0)
    assert sel.select([], 0.0, 0.0) is None
    assert sel.current is None


# --------------------------------------------------------------- preprocess
def _original_preprocess(frame_bgra: np.ndarray, imgsz: int) -> np.ndarray:
    """The exact tensor math of the original test1.py (reference).

    Original lines 96-101::

        img = np.array(screenshot)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        im = cv2.resize(img_bgr, (640, 640))
        im = torch.from_numpy(im.transpose((2, 0, 1))[::-1].copy()).to(self.device).float() / 255
    """
    import cv2

    img_bgr = cv2.cvtColor(frame_bgra, cv2.COLOR_BGRA2BGR)
    im = cv2.resize(img_bgr, (imgsz, imgsz))
    return im.transpose((2, 0, 1))[::-1].copy().astype(np.float32) / 255.0


def test_preprocess_matches_original_math():
    from app.detector import preprocess

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 256, size=(96, 96, 4), dtype=np.uint8)
    got = preprocess(frame, 96).numpy()[0]
    ref = _original_preprocess(frame, 96)  # already /255 in the helper
    assert got.dtype == np.float32
    assert np.allclose(got, ref, atol=1e-6)


def test_preprocess_resizes_non_square_frames():
    from app.detector import preprocess

    frame = np.zeros((80, 120, 4), dtype=np.uint8)
    out = preprocess(frame, 64)
    assert tuple(out.shape) == (1, 3, 64, 64)
    assert float(out.max()) == 0.0


def test_overlay_handles_readonly_frames():
    """mss frames are backed by a read-only bytes buffer."""
    from app.overlay import draw, to_bgr

    raw = np.frombuffer(bytes(64 * 64 * 4), dtype=np.uint8).reshape(64, 64, 4)  # read-only
    assert not raw.flags.writeable
    assert to_bgr(raw).flags.writeable

    det = Detection(4, 4, 20, 20, 0.9, 0)
    out = draw(
        raw,
        [det],
        target=det,
        fps=12.5,
        latency_ms=8.0,
        active=True,
        dry_run=True,
        names={0: "head"},
    )
    assert out.shape == (64, 64, 3)
    assert out.flags.writeable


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
