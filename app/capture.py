"""Screen capture (mss) with Windows DPI awareness.

The capture region is a square of side ``fov`` centred on the chosen monitor,
clamped to the monitor bounds so that ``grab()`` never fails on odd setups.
The returned array is a *view* over the BGRA frame produced by mss: no copy is
made, so callers must not keep it alive after the next ``grab()`` call.
"""
from __future__ import annotations

import ctypes
import sys
import time

import numpy as np

try:  # mss is only needed at runtime, not for unit tests of the controller
    import mss
except ImportError:  # pragma: no cover
    mss = None

__all__ = ["ScreenCapture", "enable_dpi_awareness"]


def enable_dpi_awareness() -> bool:
    """Tell Windows that this process handles physical pixels itself.

    Without this, capture coordinates and ``GetSystemMetrics`` are virtualised
    on displays scaled above 100% and the FOV is silently misplaced/scaled.
    """
    if sys.platform != "win32":
        return False
    try:  # per-monitor v2 (Windows 8.1+)
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return True
    except (AttributeError, OSError):
        pass
    try:
        ctypes.windll.user32.SetProcessDPIAware()
        return True
    except (AttributeError, OSError):  # pragma: no cover
        return False


class ScreenCapture:
    """Grab a square region of a monitor as a BGRA numpy view."""

    def __init__(self, fov: int = 640, monitor: int = 1):
        if mss is None:  # pragma: no cover
            raise ImportError("mss is required for screen capture: pip install mss")
        self.fov = int(fov)
        self._sct = mss.mss()
        monitors = self._sct.monitors
        index = int(monitor) if 0 <= int(monitor) < len(monitors) else 1
        mon = monitors[index]

        # Clamp the square to the monitor and centre it.
        side = min(self.fov, mon["width"], mon["height"])
        left = mon["left"] + (mon["width"] - side) // 2
        top = mon["top"] + (mon["height"] - side) // 2
        self.region = {"left": left, "top": top, "width": side, "height": side}
        self.side = side
        self._monitor = mon
        self._last = 0.0
        self.fps = 0.0

    # ------------------------------------------------------------------
    @property
    def center(self) -> tuple[float, float]:
        """Absolute screen coordinates of the capture centre (the aim point)."""
        return self.region["left"] + self.side / 2, self.region["top"] + self.side / 2

    def grab(self) -> np.ndarray:
        """Return the current frame as an ``(H, W, 4)`` BGRA view."""
        shot = self._sct.grab(self.region)
        buf = np.frombuffer(shot.bgra, dtype=np.uint8)
        self._tick()
        return buf.reshape(shot.height, shot.width, 4)

    def _tick(self) -> None:
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if dt > 0:
            self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt) if self.fps else 1.0 / dt

    def close(self) -> None:
        """Release the underlying mss handle."""
        try:
            self._sct.close()
        except Exception:  # noqa: BLE001 - best effort cleanup
            pass
