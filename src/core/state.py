"""Application state management.
Centralized state for menus, shapes, and gesture tracking.

Navigation (edge-triggered, see src/input/gestures.py detectors):
  - Fist → pinch → pinch opens the main menu (rising edges, in window).
  - In the open menu, a closed fist "grabs the air" and wrist movement
    rotates the carousel; pulling the grabbed front ball toward the
    camera (hand scale grows) selects it on a spring.
  - Both-fists hold cancels/returns (edge: release re-arms).
  - Every transition sets a cooldown (AppState.nav_guard_until) so one
    continuous pose cannot cascade through two transitions — the bug
    where exiting mouse control immediately triggered Quit.
"""
from dataclasses import dataclass, field
from typing import Optional
import time

from src.core.config import config
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.core.threads import CameraStream, DetectionThread


@dataclass(slots=True)
class MenuState:
    """Main menu state — single source: `phase` mirrors `menu_state`."""
    phase: int = 0  # 0 = closed, 1 = open (mirrors menu_state)
    cx: int = 0
    cy: int = 0
    hovered_idx: int = -1
    action: Optional[str] = None
    rotation: float = 0.0
    rotation_frozen: float = 0.0
    cursor_x: Optional[int] = None
    cursor_y: Optional[int] = None
    menu_state: str = "idle"  # idle | open (no close_requested — see NavGuard)

    # --- edge-detector internals (FistTwoPinch / Hold) ---
    open_stage: int = 0
    open_deadline: float = 0.0
    prev_fist: bool = False
    prev_pinch: bool = False
    cancel_ctr: int = 0
    cancel_armed: bool = False

    # --- legacy compat (kept for importers/tests) ---
    tap_count: int = 0
    tap_deadline: float = 0.0
    tap_armed: bool = False
    tap_prev_fist: bool = False
    double_fist_ctr: int = 0
    fist_last_open_time: float = 0.0

    def reset(self):
        """Reset to initial closed/idle state and re-arm detectors."""
        self.phase = 0
        self.menu_state = "idle"
        self.hovered_idx = -1
        self.action = None
        self.cursor_x = None
        self.cursor_y = None
        self.tap_count = 0
        self.tap_deadline = 0.0
        self.tap_armed = False
        self.tap_prev_fist = False
        self.open_stage = 0
        self.open_deadline = 0.0
        self.prev_fist = False
        self.prev_pinch = False
        self.cancel_ctr = 0
        self.cancel_armed = False
        self.double_fist_ctr = 0
        self.fist_last_open_time = 0.0

    def open(self, cx: int, cy: int):
        self.cx, self.cy = cx, cy
        self.phase = 1
        self.menu_state = "open"
        self.hovered_idx = -1
        self.cursor_x = self.cursor_y = None
        self.rotation_frozen = self.rotation
        self.tap_count = 0
        self.cancel_ctr = 0

    def close(self):
        self.phase = 0
        self.menu_state = "idle"
        self.cursor_x = self.cursor_y = None
        self.tap_count = 0
        self.cancel_ctr = 0
        self.double_fist_ctr = 0


@dataclass(slots=True)
class ShapeMenuState:
    """Shapes spawn menu state."""
    phase: int = 0
    cx: int = 0
    cy: int = 0
    hovered_idx: int = -1
    rotation: float = 0.0
    rotation_frozen: float = 0.0
    cursor_x: Optional[int] = None
    cursor_y: Optional[int] = None
    state: str = "idle"  # idle | open
    double_fist_ctr: int = 0

    # edge-detector internals
    prev_pinch: bool = False
    hold_armed: bool = False

    def reset(self):
        """Reset to initial state."""
        self.phase = 0
        self.state = "idle"
        self.hovered_idx = -1
        self.double_fist_ctr = 0
        self.prev_pinch = False
        self.hold_armed = False

    def open(self, cx: int, cy: int):
        self.cx, self.cy = cx, cy
        self.phase = 1
        self.state = "open"
        self.hovered_idx = -1
        self.cursor_x = self.cursor_y = None
        self.rotation_frozen = self.rotation
        self.double_fist_ctr = 0

    def close(self):
        self.phase = 0
        self.state = "idle"
        self.hovered_idx = -1
        self.double_fist_ctr = 0


@dataclass(slots=True)
class AppState:
    """Main application state container."""
    # Camera/display
    detect_w: int = 640
    detect_h: int = 360
    display_w: int = 1280
    display_h: int = 720
    sx: float = 1.0
    sy: float = 1.0

    # Current mode: 'menu' | 'shapes' | 'mouse' | 'glob'
    mode: str = 'menu'

    # Menu action (set by MenuMode when user selects, consumed by main loop)
    action: Optional[str] = None

    # Camera & detection thread references (set by main() after startup)
    cam: 'CameraStream | None' = None
    det: 'DetectionThread | None' = None

    # Menu states
    menu: MenuState = field(default_factory=MenuState)
    shape_menu: ShapeMenuState = field(default_factory=ShapeMenuState)

    # Shapes
    shapes: list = field(default_factory=list)
    shapes_active: bool = False
    double_fist_counter: int = 0
    last_touched_shape: Optional[object] = None
    spawn_cooldown: int = 0

    # --- Navigation guard (cross-mode leakage fix) ---
    # Monotonic timestamp (time.monotonic) until which all navigation
    # gestures are ignored — prevents one held pose from firing the
    # exit of one mode and the entry/quit of the next.
    nav_guard_until: float = 0.0
    # Small extra delay after returning from a blocking child mode so
    # a still-held ESC/tap doesn't quit the whole app.
    nav_guard_s: float = config.gesture.nav_guard_s

    # Gesture tracking
    fist_now: bool = False
    pinch_now: bool = False
    both_fists_now: bool = False

    # Timing
    fps: float = 0.0
    last_time: float = field(default_factory=time.time)

    def __post_init__(self):
        self.update_scale()

    def update_scale(self):
        """Update scale factors from display/detect dimensions."""
        self.sx = self.display_w / max(self.detect_w, 1)
        self.sy = self.display_h / max(self.detect_h, 1)

    def nav_guarded(self) -> bool:
        """True while the post-transition cooldown is active."""
        return time.monotonic() < self.nav_guard_until

    def trigger_nav_guard(self, seconds: float | None = None):
        """Start the cooldown — call on every mode/menu transition."""
        self.nav_guard_until = time.monotonic() + (
            self.nav_guard_s if seconds is None else seconds)


# Global state instance
app_state = AppState()