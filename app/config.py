"""Runtime configuration and command-line interface.

All tunables live in one dataclass so that the rest of the code never reads
module-level globals.  Values can be overridden from the command line, which
also makes the benchmark script reuse the exact same settings as the app.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]  # repository root


@dataclass
class Config:
    """Settings for the real-time detector + visual-follow controller."""

    # ---- model ---------------------------------------------------------
    model: Path = ROOT / "weights" / "best.pt"
    imgsz: int = 640            # network input size (must be a multiple of 32)
    conf: float = 0.40          # confidence threshold
    iou: float = 0.50           # NMS IoU threshold
    max_det: int = 20           # cap on detections kept per frame
    classes: tuple[int, ...] = ()   # keep only these class ids (empty = all)
    device: str = "auto"        # auto | cpu | cuda:0 ...
    half: bool = True           # FP16 inference on CUDA

    # ---- capture -------------------------------------------------------
    fov: int = 640              # side length of the centred square capture region
    monitor: int = 1            # mss monitor index (1 = primary)

    # ---- aiming --------------------------------------------------------
    aim_bias: float = 0.2       # 0 = top of the box, 1 = bottom (0.2 ~ head)
    gain: float = 1.0           # pixels of mouse motion per pixel of offset
    deadzone: float = 1.5       # ignore offsets smaller than this (px)
    near_dist: float = 20.0     # offsets below this are damped ...
    near_damping: float = 0.8   # ... by this factor
    jitter: float = 2.0         # uniform random noise added to each axis (px)
    max_step: int = 160         # hard clamp on one frame's mouse delta (px)
    lock: bool = True           # prefer the previously tracked target
    lock_iou: float = 0.30      # IoU needed to keep tracking the old target

    # ---- runtime -------------------------------------------------------
    dry_run: bool = False       # detect + draw, but never move the mouse
    show: bool = True           # show the annotated preview window
    record: str = ""            # optional output .mp4 path
    max_fps: float = 0.0        # 0 = unlimited
    idle_detect: bool = False   # keep running inference while the hotkey is released
    verbose: bool = False

    # ---- hotkeys -------------------------------------------------------
    hotkey_mouse: str = "x1"    # mouse side button held to activate
    hotkey_key: str = "alt_l"   # or hold this key

    def __post_init__(self):
        self.model = Path(self.model)
        if self.imgsz % 32:
            raise ValueError(f"imgsz must be a multiple of 32, got {self.imgsz}")
        if self.fov <= 0:
            raise ValueError(f"fov must be positive, got {self.fov}")
        if not 0.0 < self.conf <= 1.0:
            raise ValueError(f"conf must be in (0, 1], got {self.conf}")
        if not 0.0 < self.iou <= 1.0:
            raise ValueError(f"iou must be in (0, 1], got {self.iou}")
        if self.max_step < 1:
            raise ValueError(f"max_step must be >= 1, got {self.max_step}")
        if not 0.0 <= self.aim_bias <= 1.0:
            raise ValueError(f"aim_bias must be in [0, 1], got {self.aim_bias}")

    # ------------------------------------------------------------------
    @classmethod
    def from_args(cls, argv: list[str] | None = None) -> "Config":
        """Build a config from CLI arguments (``--help`` lists everything)."""
        p = argparse.ArgumentParser(
            prog="main.py",
            description="YOLOv5 real-time detection + visual-follow controller (educational use only).",
            epilog="Example: python main.py --dry-run --show  # no mouse movement",
            formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        )
        d = cls()
        from app import __version__ as _version

        p.add_argument("--version", action="version", version=f"%(prog)s {_version}")
        g_model = p.add_argument_group("model")
        g_model.add_argument("--model", type=Path, default=d.model, help="path to the .pt weights")
        g_model.add_argument("--imgsz", type=int, default=d.imgsz, help="network input size (multiple of 32)")
        g_model.add_argument("--conf", type=float, default=d.conf, help="confidence threshold")
        g_model.add_argument("--iou", type=float, default=d.iou, help="NMS IoU threshold")
        g_model.add_argument("--max-det", type=int, default=d.max_det, dest="max_det",
                             help="maximum boxes kept per frame")
        g_model.add_argument("--classes", type=int, nargs="+", default=list(d.classes),
                             help="class ids to keep (empty = all)")
        g_model.add_argument("--device", default=d.device, help="auto | cpu | cuda:0")
        g_model.add_argument("--no-half", action="store_false", dest="half",
                             help="disable FP16 inference on CUDA")

        g_cap = p.add_argument_group("capture")
        g_cap.add_argument("--fov", type=int, default=d.fov,
                           help="side length of the centred square capture region")
        g_cap.add_argument("--monitor", type=int, default=d.monitor, help="mss monitor index (1 = primary)")

        g_aim = p.add_argument_group("aiming")
        g_aim.add_argument("--aim-bias", type=float, default=d.aim_bias, dest="aim_bias",
                           help="0 = box top, 0.5 = centre, 1 = box bottom")
        g_aim.add_argument("--gain", type=float, default=d.gain,
                           help="mouse pixels per target pixel")
        g_aim.add_argument("--deadzone", type=float, default=d.deadzone,
                           help="ignore target offsets smaller than this (px)")
        g_aim.add_argument("--near-dist", type=float, default=d.near_dist, dest="near_dist",
                           help="distance below which movement is damped (px)")
        g_aim.add_argument("--near-damping", type=float, default=d.near_damping, dest="near_damping",
                           help="speed factor applied inside --near-dist")
        g_aim.add_argument("--jitter", type=float, default=d.jitter,
                           help="uniform noise added to each axis (px, human-like)")
        g_aim.add_argument("--max-step", type=int, default=d.max_step, dest="max_step",
                           help="hard clamp on one frame's mouse delta (px)")
        g_aim.add_argument("--no-lock", action="store_false", dest="lock",
                           help="disable temporal target locking")
        g_aim.add_argument("--lock-iou", type=float, default=d.lock_iou, dest="lock_iou",
                           help="IoU required to keep tracking the previous target")

        g_run = p.add_argument_group("runtime")
        g_run.add_argument("--dry-run", action="store_true", dest="dry_run",
                           help="detect and draw, but never move the mouse")
        g_run.add_argument("--no-show", action="store_false", dest="show",
                           help="do not open the preview window")
        g_run.add_argument("--record", default=d.record, help="write the annotated view to this .mp4")
        g_run.add_argument("--max-fps", type=float, default=d.max_fps, dest="max_fps",
                           help="frame-rate cap (0 = unlimited)")
        g_run.add_argument("--idle-detect", action="store_true", dest="idle_detect",
                           help="keep running inference while the hotkey is released")
        g_run.add_argument("-v", "--verbose", action="store_true", help="log every detection")

        g_hk = p.add_argument_group("hotkeys")
        g_hk.add_argument("--hotkey-mouse", default=d.hotkey_mouse, dest="hotkey_mouse",
                          help="mouse button held to activate (x1, x2, left, right ...)")
        g_hk.add_argument("--hotkey-key", default=d.hotkey_key, dest="hotkey_key",
                          help="or a keyboard key held to activate (alt_l, ctrl_r, f, ...)")

        a = p.parse_args(argv)
        a.classes = tuple(a.classes)
        return cls(**{f.name: getattr(a, f.name) for f in fields(cls) if hasattr(a, f.name)})
