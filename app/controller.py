"""Mouse control: turn a pixel offset into a human-ish relative mouse move.

Two problems the original implementation had are fixed here:

1. **Sub-pixel truncation** – ``int(dx)`` threw away the fractional part every
   frame, so offsets below 1 px never moved the mouse and the crosshair could
   stall on a target that was 0.8 px away.  The remainder is now accumulated.
2. **Unbounded jumps** – a single noisy detection could request a 300 px move.
   ``max_step`` clamps the per-frame delta and drops the leftover residual.

The movement curve (dead-zone -> damping near the target -> optional jitter) is
kept configurable through :class:`app.config.Config`.
"""
from __future__ import annotations

import ctypes
import math
import random
from dataclasses import dataclass, field

_SEND_EVENT_MOVE = 0x0001  # relative move
_INPUT_MOUSE = 0


@dataclass
class AimStats:
    """Rolling counters useful for the on-screen overlay."""

    frames: int = 0
    moves: int = 0
    travel: float = 0.0

    def add(self, ix: int, iy: int) -> None:
        self.frames += 1
        if ix or iy:
            self.moves += 1
            self.travel += math.hypot(ix, iy)


class MouseController:
    """Convert ``(offset_x, offset_y)`` into integer relative mouse deltas."""

    def __init__(self, cfg):
        self.cfg = cfg
        self._res_x = 0.0  # sub-pixel carry
        self._res_y = 0.0
        self.stats = AimStats()
        self.last_delta: tuple[int, int] = (0, 0)

    # ------------------------------------------------------------------
    def reset(self) -> None:
        """Forget the accumulated sub-pixel remainder."""
        self._res_x = self._res_y = 0.0
        self.last_delta = (0, 0)

    def step(self, offset_x: float, offset_y: float) -> tuple[int, int]:
        """Apply one control step and return the integer delta actually sent."""
        cfg = self.cfg
        dist = math.hypot(offset_x, offset_y)
        if dist < cfg.deadzone:
            self.last_delta = (0, 0)
            return self.last_delta

        dx = offset_x * cfg.gain
        dy = offset_y * cfg.gain

        if dist < cfg.near_dist:  # slow down when almost on target
            dx *= cfg.near_damping
            dy *= cfg.near_damping

        if cfg.jitter > 0:
            dx += random.uniform(-cfg.jitter, cfg.jitter)
            dy += random.uniform(-cfg.jitter, cfg.jitter)

        # accumulate the fraction we cannot express with integer mouse events
        self._res_x += dx
        self._res_y += dy
        ix, iy = int(self._res_x), int(self._res_y)
        self._res_x -= ix
        self._res_y -= iy

        if abs(ix) > cfg.max_step or abs(iy) > cfg.max_step:
            ix = max(-cfg.max_step, min(cfg.max_step, ix))
            iy = max(-cfg.max_step, min(cfg.max_step, iy))
            self._res_x = self._res_y = 0.0  # do not replay the clamped excess

        if not cfg.dry_run:
            self._move(ix, iy)

        self.stats.add(ix, iy)
        self.last_delta = (ix, iy)
        return self.last_delta

    # ------------------------------------------------------------------
    @staticmethod
    def _move(dx: int, dy: int) -> None:
        """Send a relative mouse move (no-op on non-Windows platforms)."""
        if dx == 0 and dy == 0:
            return
        try:
            ctypes.windll.user32.mouse_event(_SEND_EVENT_MOVE, dx, dy, 0, 0)
        except (AttributeError, OSError):  # pragma: no cover - non-Windows
            pass


class TargetSelector:
    """Pick which detection to aim at, with optional temporal locking.

    Locking keeps the crosshair on one target instead of jumping between two
    similar boxes every frame (the source of visible "flicker" in the original
    nearest-by-L1 implementation).
    """

    def __init__(self, cfg):
        self.cfg = cfg
        self.current: object | None = None

    def reset(self) -> None:
        self.current = None

    def select(self, detections, aim_x: float, aim_y: float):
        """Return ``(detection, offset_x, offset_y)`` or ``None`` when nothing matches."""
        if not detections:
            self.current = None
            return None

        if self.cfg.lock and self.current is not None:
            best = max(detections, key=lambda d: d.iou(self.current))
            if best.iou(self.current) >= self.cfg.lock_iou:
                self.current = best
                return self._result(best, aim_x, aim_y)

        # nearest by squared distance to the aim point (not L1, which biases axes)
        best = min(detections, key=lambda d: self._dist2(d, aim_x, aim_y))
        self.current = best
        return self._result(best, aim_x, aim_y)

    def _result(self, det, aim_x: float, aim_y: float):
        px, py = det.aim_point(self.cfg.aim_bias)
        return det, px - aim_x, py - aim_y

    @staticmethod
    def _dist2(det, aim_x: float, aim_y: float) -> float:
        px, py = det.center
        return (px - aim_x) ** 2 + (py - aim_y) ** 2
