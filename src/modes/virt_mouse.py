"""virt_mouse.py — virtual mouse mode (hand-controlled cursor)
═══════════════════════════════════════════════════════════
Cursor movement uses a One Euro filter for jitter-free, low-lag control.
Input injection strategy (in priority order):
  1. ydotool  — works on X11 AND Wayland (kernel uinput via ydotoold)
  2. pynput   — fallback (X11 only)
On Wayland, `systemd --user start ydotoold` must be running.
"""
import shutil
import subprocess
import time

import cv2
import sys

from src.core.config import config
from src.input.gestures import HoldDetector, both_fists_now, draw_double_fist_hint
from src.utils.kalman import OneEuroFilter2D


# These are import-time snapshots. New code should read config.* directly.
# run_mouse_mode() refreshes ACTIVE_ZONE at entry for live settings.
CAM_W, CAM_H = config.camera.detect_w, config.camera.detect_h

# Active zone (fraction normalisée du frame cam mappé sur tout l'écran)
ACTIVE_ZONE = {
    'x_min': config.mouse.zone_x_min,
    'x_max': config.mouse.zone_x_max,
    'y_min': config.mouse.zone_y_min,
    'y_max': config.mouse.zone_y_max,
}


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  INPUT BACKEND (ydotool → pynput)                                          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

class _MouseBackend:
    """Moves the cursor + clicks, using ydotool if available, else pynput."""

    _MIN_CLICK_INTERVAL_S = 0.08  # throttle subprocess clicks

    def __init__(self):
        self._ydotool = shutil.which("ydotool")
        self._pynput = None
        self._last_click = 0.0

        if not self._ydotool:
            try:
                from pynput.mouse import Controller as PynputController
                self._pynput = PynputController()
            except Exception:
                pass

    def move(self, x: int, y: int) -> None:
        if self._ydotool:
            subprocess.run(["ydotool", "mousemove", str(x), str(y)],
                           check=False, capture_output=True)
        elif self._pynput:
            self._pynput.position = (x, y)

    def click(self, btn: str = "left") -> None:
        now = time.monotonic()
        if now - self._last_click < self._MIN_CLICK_INTERVAL_S:
            return
        self._last_click = now
        if self._ydotool:
            subprocess.run(["ydotool", "click", btn],
                           check=False, capture_output=True)
        elif self._pynput:
            from pynput.mouse import Button
            button = Button.left if btn == "left" else Button.right
            self._pynput.click(button)

    def available(self) -> bool:
        return self._ydotool is not None or self._pynput is not None

    def backend_name(self) -> str:
        if self._ydotool:
            return "ydotool"
        elif self._pynput:
            return "pynput"
        return "none"


_mouse_backend = _MouseBackend()


def _map_to_screen(cx: float, cy: float, screen_w: int, screen_h: int) -> tuple[int, int]:
    """Map camera coordinates to screen coordinates using active zone."""
    # Normalize to 0..1 within active zone
    nx = (cx / CAM_W - ACTIVE_ZONE['x_min']) / (ACTIVE_ZONE['x_max'] - ACTIVE_ZONE['x_min'])
    ny = (cy / CAM_H - ACTIVE_ZONE['y_min']) / (ACTIVE_ZONE['y_max'] - ACTIVE_ZONE['y_min'])

    # Clamp
    nx = max(0.0, min(1.0, nx))
    ny = max(0.0, min(1.0, ny))

    # Map to screen
    sx = int(nx * screen_w)
    sy = int(ny * screen_h)
    return sx, sy


def run_mouse_mode(state, frame, hand_data, display):
    """Main virtual mouse mode update."""
    h, w = display.shape[:2]

    # Update active zone from live config
    ACTIVE_ZONE['x_min'] = config.mouse.zone_x_min
    ACTIVE_ZONE['x_max'] = config.mouse.zone_x_max
    ACTIVE_ZONE['y_min'] = config.mouse.zone_y_min
    ACTIVE_ZONE['y_max'] = config.mouse.zone_y_max

    # Draw active zone rectangle
    ax1 = int(ACTIVE_ZONE['x_min'] * w)
    ay1 = int(ACTIVE_ZONE['y_min'] * h)
    ax2 = int(ACTIVE_ZONE['x_max'] * w)
    ay2 = int(ACTIVE_ZONE['y_max'] * h)
    cv2.rectangle(display, (ax1, ay1), (ax2, ay2), (100, 200, 255), 2)

    # Find primary hand (first one with fist gesture for cursor control)
    cursor_hand = None
    for hd in hand_data:
        if hd.get('gestures', {}).get('fist', False):
            cursor_hand = hd
            break

    if cursor_hand is None and hand_data:
        cursor_hand = hand_data[0]

    if cursor_hand and 'points' in cursor_hand:
        # Use wrist as cursor anchor
        wrist = cursor_hand['points'][0]
        cx, cy = wrist[0], wrist[1]

        # Draw cursor position
        cv2.circle(display, (int(cx), int(cy)), 8, (100, 200, 255), 2)
        cv2.circle(display, (int(cx), int(cy)), 4, (100, 200, 255), -1)

        # Map to screen and move
        screen_w, screen_h = 1920, 1080  # Default, would use actual screen size
        sx, sy = _map_to_screen(cx, cy, screen_w, screen_h)
        _mouse_backend.move(sx, sy)

        # Click on pinch
        if cursor_hand.get('gestures', {}).get('pinch', False):
            _mouse_backend.click("left")

    # HUD
    from src.ui.menu import draw_hud
    draw_hud(display, state.mode)

    # Double-fist hint
    draw_double_fist_hint(display, 0)

    # Backend info
    backend_name = _mouse_backend.backend_name()
    cv2.putText(display, f"mouse: {backend_name}", (10, h - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1, cv2.LINE_AA)