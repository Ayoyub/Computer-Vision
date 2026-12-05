"""Application modes: menu, shapes, mouse, glob.
Each mode is a self-contained class with its own state and logic.

Navigation model (edge-triggered, see src/input/gestures.py):
  - Fist → pinch → pinch (FistTwoPinch) opens the main menu and the
    shapes spawn menu. Each tap must rise (release between taps).
  - In an open carousel, a closed fist "grabs the air": wrist movement
    rotates the ring (direct manipulation, spring-smoothed).
  - Select by grabbing the front ball and pulling it toward you:
    hand scale grows, the ball scales up with a 0-100% progress ring
    in the item colour, crossing the pull threshold selects it.
    No pinch-select.
  - Both-fists hold (HoldDetector) is the universal BACK gesture: it
    fires once per hold and requires release before it can fire again.
    Back goes one level up: spawn menu → shapes, shapes → main menu,
    mouse/glob → main menu, main menu → closed. It never advances
    forward and never quits the app.
  - Every transition calls AppState.trigger_nav_guard() and resets the
    detectors. The guard suppresses an immediate re-open by the same
    fist+pinches sequence (the old mouse-exit → Quit cascade was the
    same pose firing two layers). Detectors require a neutral frame
    before they re-arm.
  - Quit is only reachable from the open main-menu carousel.
"""
import cv2
import math
import time

from src.core.config import config
from src.core.state import app_state
from src.input.gestures import (HoldDetector, FistTwoPinch,
                                fist_now, both_fists_now, pinch_now, pinch_rising,
                                draw_double_fist_hint,
                                read_two_hand_spread)
from src.input.hand_detect import hand_detect
from src.render.shapes import MatrixSphere3D, MatrixPyramid3D
from src.ui.menu import (draw_carousel, draw_hud, draw_gesture_hints,
                         draw_hint, draw_spread_indicator,
                         _get_front_option_idx, carousel_item_pos,
                         pull_progress_from_ratio,
                         MENU_OPTIONS, SHAPE_OPTIONS,
                         RotationSpring)
from src.ui import tokens as T
from src.render import td
from src.modes import glob_metal
from src.modes import virt_mouse


class RotationSpring:
    """Critically-damped spring for smooth rotation following wrist."""

    def __init__(self, damping: float = 1.0):
        self.damping = damping
        self.target = 0.0
        self.current = 0.0
        self.velocity = 0.0

    def update(self, target: float, dt: float):
        self.target = target
        # Critically damped spring
        error = self.target - self.current
        self.velocity += error * 25.0 * dt
        self.velocity *= self.damping
        self.current += self.velocity * dt

    def set(self, value: float):
        self.current = self.target = value
        self.velocity = 0.0


def _get_front_option_idx(rotation: float, n: int) -> int:
    """Get index of option at front angle (270 deg = bottom)."""
    angle = (rotation + 90) % 360
    return int(round(angle / (360 / n))) % n


def carousel_item_pos(cx: int, cy: int, radius_x: float, radius_z: float,
                      rotation: float, idx: int, n: int) -> tuple:
    """Calculate 2D position of carousel item at given rotation."""
    angle = rotation + idx * (360 / n)
    rad = math.radians(angle)
    x = cx + radius_x * math.sin(rad)
    y = cy + radius_z * math.cos(rad)
    return x, y


def pull_progress_from_ratio(ratio: float) -> float:
    """Map hand scale ratio to 0-1 pull progress using config gain."""
    lo = config.menu.pull_scale_min
    hi = config.menu.pull_scale_max
    if hi <= lo:
        return 0.0
    return max(0.0, min(1.0, (ratio - lo) / (hi - lo) * config.menu.pull_scale_gain))


class MenuMode:
    """Main radial menu mode."""

    def __init__(self, state):
        self.state = state
        self.opener = FistTwoPinch()
        self.hold = HoldDetector()
        self.rotation_spring = RotationSpring()
        self.pull_armed = False

    def enter(self):
        self.state.menu.reset()
        self.state.trigger_nav_guard()

    def update(self, frame, hand_data, display):
        h, w = display.shape[:2]
        cx, cy = w // 2, h // 2

        # Update gesture state
        fist = any(h.get('gestures', {}).get('fist', False) for h in hand_data)
        pinch = any(h.get('gestures', {}).get('pinch', False) for h in hand_data)
        both_fists = both_fists_now(hand_data)

        self.state.fist_now = fist
        self.state.pinch_now = pinch
        self.state.both_fists_now = both_fists

        # Menu closed: detect opener sequence
        if self.state.menu.phase == 0:
            if self.opener.update(fist, pinch):
                self.state.menu.open(cx, cy)
                self.state.trigger_nav_guard()
            draw_hud(display, self.state.mode)
            return

        # Menu open: update rotation from wrist
        wrist_y = None
        for h in hand_data:
            if h.get('gestures', {}).get('fist', False):
                wrist_y = h['points'][0][1]
                break

        if wrist_y is not None and fist:
            # Grab rotation
            delta = (cy - wrist_y) * config.menu.carousel_sensitivity
            self.state.menu.rotation += delta
            self.state.menu.rotation_frozen = self.state.menu.rotation
        else:
            # Spring back to nearest item when released
            target = _get_front_option_idx(self.state.menu.rotation, len(MENU_OPTIONS))
            target_angle = target * (360 / len(MENU_OPTIONS))
            self.rotation_spring.update(target_angle, 1/60)
            self.state.menu.rotation = self.rotation_spring.current

        # Hover detection
        self.state.menu.hovered_idx = _get_front_option_idx(self.state.menu.rotation, len(MENU_OPTIONS))

        # Pull-to-select
        hand_scale = 1.0
        for h in hand_data:
            if h.get('gestures', {}).get('fist', False):
                pts = h['points']
                hand_scale = math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]) / 100.0
                break

        progress = pull_progress_from_ratio(hand_scale)
        if progress > 0.9 and not self.pull_armed:
            self.pull_armed = True
            idx = self.state.menu.hovered_idx
            if 0 <= idx < len(MENU_OPTIONS):
                self.state.action = MENU_OPTIONS[idx][0]
                self.state.trigger_nav_guard()
        elif progress < 0.1:
            self.pull_armed = False

        # Back gesture
        if self.hold.update(both_fists):
            self.state.menu.close()
            self.state.trigger_nav_guard()

        # Draw
        draw_carousel(display, self.state.menu, MENU_OPTIONS, cx, cy, progress)
        draw_hud(display, self.state.mode)
        draw_gesture_hints(display, fist, pinch, self.hold._counter / max(1, self.hold.min_frames),
                          self.state.spawn_cooldown)


class ShapesMode:
    """3D shapes spawn/manipulation mode."""

    def __init__(self, state):
        self.state = state
        self.opener = FistTwoPinch()
        self.hold = HoldDetector()
        self.spawn_spring = RotationSpring()

    def enter(self):
        self.state.shape_menu.reset()
        self.state.trigger_nav_guard()

    def update(self, frame, hand_data, display):
        h, w = display.shape[:2]
        cx, cy = w // 2, h // 2

        fist = any(h.get('gestures', {}).get('fist', False) for h in hand_data)
        pinch = any(h.get('gestures', {}).get('pinch', False) for h in hand_data)
        both_fists = both_fists_now(hand_data)

        self.state.fist_now = fist
        self.state.pinch_now = pinch
        self.state.both_fists_now = both_fists

        # Check for spawn menu opener
        if self.state.shape_menu.phase == 0:
            if self.opener.update(fist, pinch):
                self.state.shape_menu.open(cx, cy)
                self.state.trigger_nav_guard()
        else:
            # In spawn menu
            wrist_y = None
            for hd in hand_data:
                if hd.get('gestures', {}).get('fist', False):
                    wrist_y = hd['points'][0][1]
                    break

            if wrist_y is not None and fist:
                delta = (cy - wrist_y) * config.menu.carousel_sensitivity
                self.state.shape_menu.rotation += delta
            else:
                target = _get_front_option_idx(self.state.shape_menu.rotation, len(SHAPE_OPTIONS))
                target_angle = target * (360 / len(SHAPE_OPTIONS))
                self.spawn_spring.update(target_angle, 1/60)
                self.state.shape_menu.rotation = self.spawn_spring.current

            self.state.shape_menu.hovered_idx = _get_front_option_idx(self.state.shape_menu.rotation, len(SHAPE_OPTIONS))

            hand_scale = 1.0
            for hd in hand_data:
                if hd.get('gestures', {}).get('fist', False):
                    pts = hd['points']
                    hand_scale = math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]) / 100.0
                    break

            progress = pull_progress_from_ratio(hand_scale)
            if progress > 0.9:
                idx = self.state.shape_menu.hovered_idx
                if 0 <= idx < len(SHAPE_OPTIONS):
                    label, _, _, shape_type, radius = SHAPE_OPTIONS[idx]
                    if shape_type == "sphere":
                        self.state.shapes.append(MatrixSphere3D(cx, cy, radius))
                    elif shape_type == "pyramid":
                        self.state.shapes.append(MatrixPyramid3D(cx, cy, radius))
                    self.state.shape_menu.close()
                    self.state.shapes_active = True
                    self.state.trigger_nav_guard()

            if self.hold.update(both_fists):
                self.state.shape_menu.close()
                self.state.trigger_nav_guard()

            draw_carousel(display, self.state.shape_menu, SHAPE_OPTIONS, cx, cy, progress)
            draw_hud(display, self.state.mode)

        # Draw existing shapes
        if self.state.shapes_active:
            for shape in self.state.shapes:
                shape.draw(display)
            # Remove deleted shapes
            self.state.shapes = [s for s in self.state.shapes if not s.to_delete]


class MouseMode:
    """Virtual mouse control mode."""

    def __init__(self, state):
        self.state = state
        self.hold = HoldDetector()

    def enter(self):
        self.state.trigger_nav_guard()

    def update(self, frame, hand_data, display):
        from src.modes.virt_mouse import run_mouse_mode
        run_mouse_mode(self.state, frame, hand_data, display)

        # Back gesture
        if self.hold.update(self.state.both_fists_now):
            self.state.mode = 'menu'
            self.state.trigger_nav_guard()


class GlobMode:
    """Liquid metal glob mode."""

    def __init__(self, state):
        self.state = state
        self.hold = HoldDetector()

    def enter(self):
        self.state.trigger_nav_guard()

    def update(self, frame, hand_data, display):
        from src.modes.glob_metal import run_glob_mode
        run_glob_mode(self.state, frame, hand_data, display)

        # Back gesture
        if self.hold.update(self.state.both_fists_now):
            self.state.mode = 'menu'
            self.state.trigger_nav_guard()