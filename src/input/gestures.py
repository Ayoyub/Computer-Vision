"""Gesture detectors and gesture drawing utilities."""

import math
from dataclasses import dataclass

import cv2
import numpy as np

from src.core.config import config
from src.core.state import app_state
from src.ui import tokens as T


# These names are kept for backward-compatible importers/tests.
# New code should read config.gesture.* directly at call time.
# The sync_gesture_params() function below refreshes these snapshots.
DOUBLE_FIST_FRAMES = config.gesture.double_fist_frames
FINGER_JOIN_RATIO = config.gesture.finger_join_ratio
HAND_PROXIMITY_PX = config.gesture.hand_proximity_px
SPREAD_PX_MIN = config.gesture.spread_px_min
SPREAD_PX_MAX = config.gesture.spread_px_max
SPEED_MULT_MIN = config.gesture.speed_mult_min
SPEED_MULT_MAX = config.gesture.speed_mult_max


def sync_gesture_params() -> None:
    """Re-read gesture thresholds from config into the module constants.

    Kept for backward compatibility. New code reads config.gesture.* live.
    """
    global DOUBLE_FIST_FRAMES, FINGER_JOIN_RATIO, HAND_PROXIMITY_PX
    global SPREAD_PX_MIN, SPREAD_PX_MAX, SPEED_MULT_MIN, SPEED_MULT_MAX
    DOUBLE_FIST_FRAMES = config.gesture.double_fist_frames
    FINGER_JOIN_RATIO = config.gesture.finger_join_ratio
    HAND_PROXIMITY_PX = config.gesture.hand_proximity_px
    SPREAD_PX_MIN = config.gesture.spread_px_min
    SPREAD_PX_MAX = config.gesture.spread_px_max
    SPEED_MULT_MIN = config.gesture.speed_mult_min
    SPEED_MULT_MAX = config.gesture.speed_mult_max


@dataclass
class HoldDetector:
    """Detects a sustained both-fists hold (universal BACK gesture).

    Fires once per continuous hold; requires release to re-arm.
    """
    min_frames: int = 0
    _counter: int = 0
    _armed: bool = True

    def __post_init__(self):
        self.min_frames = config.gesture.double_fist_frames

    def update(self, both_fists: bool) -> bool:
        if both_fists:
            if self._armed:
                self._counter += 1
                if self._counter >= self.min_frames:
                    self._armed = False
                    return True
        else:
            self._counter = 0
            self._armed = True
        return False


@dataclass
class FistTwoPinch:
    """Detects Fist → Pinch → Pinch sequence (three rising edges within window).

    Used to open the main menu and the shapes spawn menu.
    """
    window_s: float = 1.0
    _stage: int = 0
    _deadline: float = 0.0
    _prev_fist: bool = False
    _prev_pinch: bool = False

    def update(self, fist: bool, pinch: bool) -> bool:
        now = time.monotonic()
        fired = False

        # Stage 0: waiting for first fist (rising)
        if self._stage == 0:
            if fist and not self._prev_fist:
                self._stage = 1
                self._deadline = now + self.window_s
        # Stage 1: waiting for first pinch (rising)
        elif self._stage == 1:
            if now > self._deadline:
                self._stage = 0
            elif pinch and not self._prev_pinch:
                self._stage = 2
                self._deadline = now + self.window_s
        # Stage 2: waiting for second pinch (rising) → FIRE
        elif self._stage == 2:
            if now > self._deadline:
                self._stage = 0
            elif pinch and not self._prev_pinch:
                fired = True
                self._stage = 0

        self._prev_fist = fist
        self._prev_pinch = pinch
        return fired


def fist_now(pts: list[tuple[float, float]]) -> bool:
    """Detect closed fist using live config thresholds."""
    hc = config.hand
    if len(pts) < 21:
        return False
    tip_mid = pts[12]  # middle finger tip
    mid_mcp = pts[9]   # middle finger MCP
    wrist = pts[0]
    dist_tip_mid = math.hypot(tip_mid[0] - mid_mcp[0], tip_mid[1] - mid_mcp[1])
    dist_wrist_mid = math.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1])
    if dist_wrist_mid == 0:
        return False
    ratio = dist_tip_mid / dist_wrist_mid
    folded = sum(1 for i in [8, 12, 16, 20]  # tip indices
                 if math.hypot(pts[i][0] - pts[i-3][0], pts[i][1] - pts[i-3][1])
                    < hc.fist_fold_scale * dist_wrist_mid)
    return ratio < hc.fist_tip_mid_ratio and folded >= hc.fist_min_folded


def pinch_now(pts: list[tuple[float, float]]) -> bool:
    """Detect pinch (thumb-index) using live config thresholds."""
    hc = config.hand
    if len(pts) < 21:
        return False
    thumb_tip = pts[4]
    index_tip = pts[8]
    wrist = pts[0]
    mid_mcp = pts[9]
    dist_pinch = math.hypot(thumb_tip[0] - index_tip[0], thumb_tip[1] - index_tip[1])
    hand_scale = math.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1])
    if hand_scale == 0:
        return False
    ratio = dist_pinch / hand_scale
    return ratio < hc.pinch_ratio_on


def pinch_rising(pts: list[tuple[float, float]]) -> bool:
    """True on the rising edge of pinch."""
    return pinch_now(pts)


def both_fists_now(hands: list[dict]) -> bool:
    """True if both hands are detected as fists."""
    if len(hands) < 2:
        return False
    return fist_now(hands[0]['points']) and fist_now(hands[1]['points'])


def check_double_fist(hands: list[dict]) -> bool:
    """Check if both hands are making fists."""
    return both_fists_now(hands)


def read_two_hand_spread(hands: list[dict], frame_w: int, frame_h: int):
    """Read two-hand spread distance for glob/metal mode.

    Returns (hand1, hand2, spread_px, norm_spread) or None.
    """
    if len(hands) < 2:
        return None
    h1 = hands[0]
    h2 = hands[1]
    if 'points' not in h1 or 'points' not in h2:
        return None
    p1 = h1['points'][9]  # middle MCP
    p2 = h2['points'][9]
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    spread = math.hypot(dx, dy)
    # Normalize to 0..1 using config bounds
    norm = (spread - config.gesture.spread_px_min) / max(1, config.gesture.spread_px_max - config.gesture.spread_px_min)
    norm = max(0.0, min(1.0, norm))
    return h1, h2, spread, norm


def draw_spread_indicator(display: np.ndarray, h1: dict, h2: dict, spread: float, norm: float):
    """Draw two-hand spread indicator (line + progress)."""
    p1 = h1['points'][9]
    p2 = h2['points'][9]
    cv2.line(display, (int(p1[0]), int(p1[1])), (int(p2[0]), int(p2[1])), T.S["accent_cyan"], 2)
    # Progress bar at midpoint
    mx = int((p1[0] + p2[0]) / 2)
    my = int((p1[1] + p2[1]) / 2)
    bar_w = 120
    bar_h = 6
    x = mx - bar_w // 2
    y = my - 20
    cv2.rectangle(display, (x, y), (x + bar_w, y + bar_h), T.S["border"], 1)
    fill_w = int(bar_w * norm)
    cv2.rectangle(display, (x, y), (x + fill_w, y + bar_h), T.S["ok"], -1)


def draw_double_fist_hint(display: np.ndarray, progress: float):
    """Draw double-fist hint at bottom center."""
    h, w = display.shape[:2]
    text = f"dual {int(progress * 100)}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.36
    thickness = 1
    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)
    x = (w - tw) // 2
    y = h - 30
    cv2.putText(display, text, (x, y), font, scale, T.S["amber"], thickness, cv2.LINE_AA)


# Import time at the end to avoid circular import issues
import time