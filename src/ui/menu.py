"""UI rendering — carousel, HUD and gesture feedback.

Design system (see src/ui/tokens.py):
  - Tokens: primitive TD inks -> semantic BGR -> component resolutions.
    This module only composes tokens; no hex / magic colour lives here.
  - Accent discipline: the cyan accent lands on ONE element — the hot
    (front) carousel item. Active gesture states use a leading dot
    (real state, WCAG: never colour-only) + label text. Two-hand resize
    adds a white grab ring + scale percent pill on the touched shape
    (see `draw_two_hand_resize`); the fill reuses semantic `ok`.
  - Type scale: title 0.52 / heading 0.44 / body 0.36 / caption 0.30,
    sentence case (all-caps hurts readability).
  - Motion: carousel rotation is spring-smoothed in the caller
    (MenuMode / ShapesMode) with a critically-damped follower —
    damping 1.0, no overshoot — and handed the wrist velocity so
    a flick continues without a seam (Apple fluid interfaces).

Canonical detection (`read_two_hand_spread`) lives in
src/input/gestures.py and is re-exported here. Rendering is enhanced
in this module so ShapesMode needs no second call site: the spread
indicator delegates its line to gestures, then adds the resize
affordance (grabbed ring, spread progress bar, pill).
"""
import math

import cv2
import numpy as np

from src.core.config import config
from src.core.state import app_state
from src.input.gestures import draw_spread_indicator as _canonical_spread
from src.input.gestures import read_two_hand_spread  # re-export (canonical in gestures)
from src.render import td
from src.render.td_render import (
    draw_line_em, draw_node_em, add_emission, bloom, make_emission,
    draw_rounded_rect, draw_pill, text_w,
    TD_WHITE, TD_CYAN, TD_BLUE,
)
from src.render.shapes import _draw_td_wireframe
from src.ui import tokens as T

# Carousel geometry — live-read from config at draw time (the module-level
# names below are import-time snapshots for backward-compatible importers).
# New code should read config.menu.* directly.
MENU_RADIUS = config.menu.radius
MENU_ICON_RADIUS = config.menu.icon_radius
CAROUSEL_SENSITIVITY = config.menu.carousel_sensitivity
FRONT_ANGLE = T.CAROUSEL_FRONT_ANGLE
ITEM_MIN_SCALE = T.CAROUSEL_MIN_SCALE
RADIUS_X_MULT = T.CAROUSEL_RADIUS_X_MULT
RADIUS_Z_MULT = T.CAROUSEL_RADIUS_Z_MULT


def sync_menu_params() -> None:
    """Refresh the snapshot names (and SHAPE_OPTIONS colours/radii) from
    config. All in-repo callers read config.menu live at draw/grab time;
    these names exist only for external importers and must be re-synced
    after any runtime config mutation.

    Kept for backward compatibility. New code reads config.menu.* directly.
    """
    global MENU_RADIUS, MENU_ICON_RADIUS, CAROUSEL_SENSITIVITY, SHAPE_OPTIONS
    MENU_RADIUS = config.menu.radius
    MENU_ICON_RADIUS = config.menu.icon_radius
    CAROUSEL_SENSITIVITY = config.menu.carousel_sensitivity
    SHAPE_OPTIONS = [
        ("Sphere",  90,  config.shapes.sphere_color,  "sphere",  80),
        ("Pyramid", 270, config.shapes.pyramid_color, "pyramid", config.shapes.pyramid_radius_initial),
        ("Cancel",    0, (100, 100, 100), None, 0),
        ("Quit",    180, (150, 50, 50), None, 0),
    ]


# Main menu options
MENU_OPTIONS = [
    ("Shapes",  90,  (180, 100, 255)),
    ("Mouse",  270,  (200, 200, 200)),
    ("Glob",   180,  (160, 220, 200)),
    ("Quit",     0,  (100, 120, 255)),
]


def draw_carousel(display: np.ndarray, menu_state, options: list, cx: int, cy: int,
                  pull_progress: float = 0.0) -> None:
    """Draw radial carousel with TD emission pipeline."""
    n = len(options)
    rotation = menu_state.rotation
    hovered = menu_state.hovered_idx

    # Emission layer
    emission = td.make_emission(display.shape[0], display.shape[1])

    for i, (label, base_angle, color, *_) in enumerate(options):
        angle = rotation + base_angle
        rad = math.radians(angle)

        # Elliptical layout
        rx = MENU_RADIUS * RADIUS_X_MULT
        rz = MENU_RADIUS * RADIUS_Z_MULT
        x = cx + rx * math.sin(rad)
        y = cy + rz * math.cos(rad)

        # Scale by depth (front = largest)
        depth_scale = (math.cos(rad) + 1) / 2  # 1 at front (270°), 0 at back
        scale = ITEM_MIN_SCALE + (1 - ITEM_MIN_SCALE) * depth_scale

        # Icon radius
        icon_r = int(MENU_ICON_RADIUS * scale)

        # Is this the front (selected) item?
        is_front = (i == hovered)
        is_pulled = is_front and pull_progress > 0

        # Draw item circle
        bgr_color = color if isinstance(color, tuple) else (255, 255, 255)
        emission_color = np.array([c / 255.0 for c in bgr_color[::-1]], dtype=np.float32)

        if is_front:
            emission_color = td.TD_CYAN  # accent on front item

        cv2.circle(emission, (int(x), int(y)), icon_r,
                   (float(emission_color[0]), float(emission_color[1]), float(emission_color[2])),
                   2, cv2.LINE_AA)

        # Pull ring on front item
        if is_pulled:
            ring_r = int(icon_r * (1 + pull_progress * 0.5))
            cv2.circle(emission, (int(x), int(y)), ring_r,
                       (float(td.TD_CYAN[0]), float(td.TD_CYAN[1]), float(td.TD_CYAN[2])),
                       T.PULL_RING_THICK, cv2.LINE_AA)

        # Label
        if scale > 0.6:
            font_scale = T.T_BODY * scale
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, T.THIN)
            tx = int(x - tw / 2)
            ty = int(y + icon_r + th + 4)
            cv2.putText(display, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, T.S["text"], T.THIN, cv2.LINE_AA)

    # Composite emission
    td.add_emission(display, emission, td.CAM_DIM, td.BLOOM_STRENGTH, td.BLOOM_KERNEL, td.BLOOM_SIGMA)


def draw_hud(display: np.ndarray, mode: str) -> None:
    """Draw top-left HUD with mode and status."""
    h, w = display.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    pad = T.HUD_PAD
    x, y = pad, pad
    line_h = T.HUD_LINE_H

    # Mode indicator
    mode_color = T.MODE_COLORS.get(mode, T.S["text"])
    cv2.putText(display, f"mode: {mode}", (x, y + line_h), font, T.T_BODY, mode_color, T.THIN, cv2.LINE_AA)

    # Camera dim
    cv2.putText(display, f"cam_dim: {td.CAM_DIM:.2f}", (x, y + line_h * 2), font, T.T_CAPTION, T.S["text_dim"], T.THIN, cv2.LINE_AA)

    # FPS
    cv2.putText(display, f"fps: {app_state.fps:.1f}", (x, y + line_h * 3), font, T.T_CAPTION, T.S["text_dim"], T.THIN, cv2.LINE_AA)


def draw_hint(display: np.ndarray, text: str, color: tuple = (255, 255, 255), y_offset: int = 18) -> None:
    """Draw a single hint line at bottom."""
    h, w = display.shape[:2]
    if y_offset is None:
        y_offset = T.HINT_Y_OFFSET
    if color is None:
        color = T.S["text"]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = T.T_CAPTION
    (tw, th), _ = cv2.getTextSize(text, font, scale, T.THIN)
    x = (w - tw) // 2
    y = h - y_offset
    cv2.putText(display, text, (x, y), font, scale, color, T.THIN, cv2.LINE_AA)


def draw_gesture_hints(display: np.ndarray, poing: bool, pincement: bool,
                       double_fist_progress: float, spawn_cooldown: int,
                       *, two_pinches: bool = False,
                       resize_progress: float | None = None) -> None:
    """Draw gesture hints as bottom-center pills (state dot + label).

    Each pill marks a real state with dot + text (never colour-only),
    sentence case, caption size. `two_pinches` adds the resize pill;
    `resize_progress` (0..1) appends the numeric percent.
    """
    h, w = display.shape[:2]
    font, scale = cv2.FONT_HERSHEY_SIMPLEX, T.T_CAPTION
    y = h - 48

    hints = []
    if poing:
        hints.append(("fist", T.S["accent_blue"], T.S["accent_blue"]))
    if pincement:
        hints.append(("pinch", T.S["ok"], T.S["ok"]))
    if double_fist_progress > 0:
        hints.append((f"dual {int(double_fist_progress * 100)}%", T.S["amber"], T.S["amber"]))
    if spawn_cooldown > 0:
        hints.append((f"cd {int(spawn_cooldown)}", T.S["text_dim"], T.S["text_dim"]))
    if two_pinches:
        if resize_progress is not None:
            pct = int(round(max(0.0, min(1.0, float(resize_progress))) * 100.0))
            hints.append((f"{T.HINT_TWO_PINCH_RESIZE} {pct}%",
                          T.S["text"], T.S["ok"]))
        else:
            hints.append((T.HINT_TWO_PINCH_RESIZE,
                          T.S["text"], T.S["ok"]))

    if not hints:
        return

    widths = [text_w(t[0], scale) + 26 for t in hints]
    total_w = sum(widths) + 8 * (len(hints) - 1)
    x = max(8, (w - total_w) // 2)
    for (label, color, dot), pw in zip(hints, widths):
        cx = x + pw // 2
        draw_pill(display, cx, y, label, font_scale=scale, color=color, dot_color=dot)
        x += pw + 8


def draw_spread_indicator(display: np.ndarray, h1: dict, h2: dict, spread: float, norm: float):
    """Draw two-hand spread indicator with resize affordance.

    Delegates the line to gestures, then adds the resize affordance
    (grabbed ring, spread progress bar, pill).
    """
    # Draw the canonical spread line
    _canonical_spread(display, h1, h2, spread, norm)

    # Add resize affordance (grabbed ring + progress pill)
    p1 = h1['points'][9]
    p2 = h2['points'][9]
    mx = int((p1[0] + p2[0]) / 2)
    my = int((p1[1] + p2[1]) / 2)

    # Grab ring
    ring_r = int(40 + norm * 60)
    cv2.circle(display, (mx, my), ring_r, T.S["accent_cyan"], T.RESIZE_RING_THICK)

    # Progress pill
    label = f"{int(norm * 100)}%"
    draw_pill(display, mx, my - ring_r - 20, label,
              font_scale=T.T_CAPTION, color=T.S["text"], dot_color=T.S["ok"])


def draw_double_fist_hint(display: np.ndarray, progress: float):
    """Draw double-fist hint at bottom center."""
    h, w = display.shape[:2]
    text = f"dual {int(progress * 100)}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = T.T_CAPTION
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (w - tw) // 2
    y = h - 18
    cv2.putText(display, text, (x, y), font, scale, T.S["amber"], thickness, cv2.LINE_AA)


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