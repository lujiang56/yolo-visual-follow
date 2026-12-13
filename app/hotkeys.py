"""Global hotkeys (activation hold + quit) built on pynput.

The listener threads only maintain state; the main loop polls
:meth:`HotkeyState.active` and :meth:`HotkeyState.should_quit`.
"""
from __future__ import annotations

import sys

try:
    from pynput import keyboard, mouse
except ImportError as exc:  # pragma: no cover
    raise ImportError("pynput is required for global hotkeys: pip install pynput") from exc

_MOUSE_BUTTONS = {
    "left": mouse.Button.left,
    "right": mouse.Button.right,
    "middle": mouse.Button.middle,
    "x1": mouse.Button.x1,
    "x2": mouse.Button.x2,
}


def _parse_key(name: str):
    """Resolve ``"alt_l"`` / ``"q"`` / ``"F8"`` to a pynput key object."""
    name = name.strip()
    alt = getattr(keyboard.Key, name, None)
    if alt is not None:
        return alt
    if len(name) == 1:
        return keyboard.KeyCode.from_char(name)
    raise ValueError(f"Unknown key name: {name!r} (use e.g. alt_l, shift, f8, q)")


class HotkeyState:
    """Hold-to-activate state machine with a quit key."""

    def __init__(self, mouse_button: str = "x1", key: str = "alt_l", quit_key: str = "q"):
        self.button = _MOUSE_BUTTONS.get(mouse_button.lower(), mouse.Button.x1)
        self.hold_key = _parse_key(key)
        self.quit_key_name = quit_key
        self._mouse_down = False
        self._key_down = False
        self._quit = False
        self._listeners = []

    # ------------------------------------------------------------------
    @property
    def active(self) -> bool:
        """True while the configured mouse button or key is held down."""
        return self._mouse_down or self._key_down

    def should_quit(self) -> bool:
        return self._quit

    def request_quit(self) -> None:
        self._quit = True

    # ------------------------------------------------------------------
    def start(self) -> "HotkeyState":
        """Start the two listener threads and return ``self``."""
        if sys.platform != "win32":
            # Listeners work elsewhere too, but the mouse controller does not.
            pass
        kb = keyboard.Listener(on_press=self._on_key_press, on_release=self._on_key_release)
        ms = mouse.Listener(on_click=self._on_click)
        for listener in (kb, ms):
            listener.daemon = True
            listener.start()
            self._listeners.append(listener)
        return self

    def stop(self) -> None:
        """Stop all listener threads (safe to call twice)."""
        for listener in self._listeners:
            try:
                listener.stop()
            except Exception:  # noqa: BLE001 - listener already gone
                pass
        self._listeners.clear()

    # ------------------------------------------------------------------
    def _on_key_press(self, key) -> None:
        try:
            char = getattr(key, "char", None)
            if char and char.lower() == self.quit_key_name.lower():
                self._quit = True
                return
            if key == self.hold_key:
                self._key_down = True
        except Exception:  # noqa: BLE001 - never let a listener die
            pass

    def _on_key_release(self, key) -> None:
        if key == self.hold_key:
            self._key_down = False

    def _on_click(self, _x, _y, button, pressed) -> None:
        if button == self.button:
            self._mouse_down = bool(pressed)
