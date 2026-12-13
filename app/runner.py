"""Main loop: capture -> detect -> select -> move -> draw.

Design notes
------------
* Inference only runs while the activation hotkey is held (``idle_detect``
  overrides this).  The original script burned a full GPU/CPU core 100% of the
  time even when the user was not aiming.
* The loop is single threaded: capture (~2 ms), inference (the dominant cost)
  and drawing are sequential, which keeps latency predictable and avoids a
  queue that would add a frame of delay.
* ``Q`` quits, as promised by the original README.
"""
from __future__ import annotations

import sys
import time
from collections import deque
from pathlib import Path

import cv2

from .capture import ScreenCapture, enable_dpi_awareness
from .config import Config
from .controller import MouseController, TargetSelector
from .detector import Detector
from .hotkeys import HotkeyState
from .overlay import draw

WINDOW = "visual-follow (Q to quit)"


class Runner:
    """Owns every resource used by the loop and shuts them down in order."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.capture = None
        self.detector = None
        self.hotkeys = None
        self.controller = MouseController(cfg)
        self.selector = TargetSelector(cfg)
        self.writer = None
        self._fps = 0.0
        self.frame_times: deque[float] = deque(maxlen=60)

    # ------------------------------------------------------------------
    def setup(self) -> None:
        cfg = self.cfg
        enable_dpi_awareness()

        self.hotkeys = HotkeyState(cfg.hotkey_mouse, cfg.hotkey_key).start()
        self.capture = ScreenCapture(cfg.fov, cfg.monitor)

        if not cfg.model.exists():
            raise FileNotFoundError(f"weights not found: {cfg.model}")
        self.detector = Detector(cfg)
        self.detector.warmup()

        print(f"[visual-follow] device={self.detector.device} model={cfg.model.name} "
              f"fov={self.capture.side}x{self.capture.side} names={list(self.detector.names.values())}")
        print(f"[visual-follow] hold '{cfg.hotkey_mouse}' or '{cfg.hotkey_key}' to aim, Q to quit"
              + ("  [DRY RUN: mouse is not moved]" if cfg.dry_run else ""))
        if cfg.show:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    # ------------------------------------------------------------------
    def run(self) -> int:
        assert self.capture and self.detector and self.hotkeys
        cfg = self.cfg
        last_frame = None
        last_target = None
        idle_sleep = 0.008

        try:
            while not self.hotkeys.should_quit():
                if not self.hotkeys.active and not cfg.idle_detect:
                    # Idle: no capture, no inference.  Keep the window alive.
                    self.controller.reset()
                    self.selector.reset()
                    last_target = None
                    if cfg.show:
                        if last_frame is not None:
                            cv2.imshow(WINDOW, last_frame)
                        if cv2.waitKey(1) & 0xFF == ord("q"):
                            break
                    time.sleep(idle_sleep)
                    continue

                t0 = time.perf_counter()
                frame = self.capture.grab()

                t1 = time.perf_counter()
                detections = self.detector.detect(frame)
                t2 = time.perf_counter()

                aim_x = aim_y = self.capture.side / 2
                picked = self.selector.select(detections, aim_x, aim_y)
                if picked is not None:
                    target, dx, dy = picked
                    self.controller.step(dx, dy)
                else:
                    target = None
                    self.controller.reset()

                t3 = time.perf_counter()
                self._update_fps(t0)
                latency = (t3 - t0) * 1e3

                if cfg.show or cfg.record:
                    self._render(frame, detections, target, latency, self.hotkeys.active)

                if self.hotkeys.should_quit():
                    break
                self._limit_fps(t3)

        except KeyboardInterrupt:
            print("\n[visual-follow] interrupted")
        finally:
            self.teardown()
        self._report()
        return 0

    # ------------------------------------------------------------------
    def _render(self, frame, detections, target, latency, active: bool) -> None:
        image = draw(
            frame,
            detections,
            target=target,
            fps=self.fps,
            latency_ms=latency,
            active=active,
            dry_run=self.cfg.dry_run,
            names=self.detector.names,
        )
        if self.cfg.record:
            if self.writer is None:
                h, w = image.shape[:2]
                self.writer = cv2.VideoWriter(str(self.cfg.record), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (w, h))
            self.writer.write(image)
        if self.cfg.show:
            cv2.imshow(WINDOW, image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                self.hotkeys.request_quit()

    def _update_fps(self, t0: float) -> None:
        self.frame_times.append(t0)
        if len(self.frame_times) > 1:
            span = self.frame_times[-1] - self.frame_times[0]
            self.fps = (len(self.frame_times) - 1) / span if span > 0 else 0.0
        else:
            self.fps = 0.0

    @property
    def fps(self) -> float:
        return getattr(self, "_fps", 0.0)

    @fps.setter
    def fps(self, value: float) -> None:
        self._fps = value

    def _limit_fps(self, t_end: float) -> None:
        if self.cfg.max_fps <= 0:
            return
        budget = 1.0 / self.cfg.max_fps
        elapsed = t_end - (self.frame_times[-1] if self.frame_times else t_end)
        remaining = budget - elapsed
        if remaining > 0:
            time.sleep(remaining)

    # ------------------------------------------------------------------
    def teardown(self) -> None:
        """Release everything; safe to call more than once."""
        if self.hotkeys:
            self.hotkeys.stop()
            self.hotkeys = None
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.cfg.show:
            cv2.destroyAllWindows()
        if self.capture:
            self.capture.close()
            self.capture = None

    def _report(self) -> None:
        stats = self.controller.stats
        if stats.frames:
            print(f"[visual-follow] control steps={stats.frames} moved={stats.moves} "
                  f"travel={stats.travel:.0f}px")


def run(cfg: Config) -> int:
    """Set up, run and tear down the application; returns a process exit code."""
    runner = Runner(cfg)
    try:
        runner.setup()
    except Exception as exc:  # noqa: BLE001 - surface setup problems clearly
        print(f"[visual-follow] ERROR: {exc}", file=sys.stderr)
        runner.teardown()
        return 1
    return runner.run()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    return run(Config.from_args(argv))
