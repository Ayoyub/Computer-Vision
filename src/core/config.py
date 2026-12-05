"""Configuration management with typed settings.
Single source of truth for all tunable parameters.
"""
from dataclasses import dataclass, field, asdict
from typing import ClassVar
import json
from pathlib import Path


@dataclass(slots=True)
class CameraConfig:
    """Camera and display settings."""
    source: int = 0
    display_w: int = 1280
    display_h: int = 720
    detect_w: int = 640
    detect_h: int = 360
    detect_auto: bool = True
    detect_hi_w: int = 1280
    detect_hi_h: int = 720
    detect_latency_budget_ms: int = 25
    camera_fps: int = 60
    buffer_size: int = 1


@dataclass(slots=True)
class DetectionConfig:
    """MediaPipe detection settings."""
    num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass(slots=True)
class SmoothingConfig:
    """One Euro filter settings."""
    min_cutoff: float = 1.0
    beta: float = 0.0
    d_cutoff: float = 1.0
    jump_ratio: float = 1.5


@dataclass(slots=True)
class HandConfig:
    """Hand gesture thresholds."""
    pinch_ratio_on: float = 0.25
    pinch_ratio_off: float = 0.35
    fist_tip_mid_ratio: float = 0.55
    fist_fold_scale: float = 0.45
    fist_min_folded: int = 3
    debounce_on: int = 2
    debounce_off: int = 4
    min_wrist_separation: float = 0.25
    pinch_fist_min_dist: float = 1.0
    pinch_fist_index_ratio: float = 0.0


@dataclass(slots=True)
class HandCalibConfig:
    """Runtime hand calibration data."""
    reference_scale_px: float = 0.0
    pinch_ratio_on: float = 0.0
    pinch_ratio_off: float = 0.0
    pinch_fist_min_dist: float = 0.0


@dataclass(slots=True)
class GestureConfig:
    """Multi-hand gesture settings."""
    double_fist_frames: int = 20
    finger_join_ratio: float = 0.50
    hand_proximity_px: int = 200
    spread_px_min: int = 40
    spread_px_max: int = 400
    speed_mult_min: float = 0.2
    speed_mult_max: float = 5.0
    nav_guard_s: float = 0.25


@dataclass(slots=True)
class MouseConfig:
    """Virtual mouse settings."""
    cursor_min_cutoff: float = 1.0
    cursor_beta: float = 0.0
    cursor_d_cutoff: float = 1.0
    zone_x_min: float = 0.10
    zone_x_max: float = 0.90
    zone_y_min: float = 0.10
    zone_y_max: float = 0.90


@dataclass(slots=True)
class MenuConfig:
    """Radial menu settings."""
    radius: int = 130
    icon_radius: int = 32
    carousel_sensitivity: float = 1.2
    pull_scale_min: float = 0.85
    pull_scale_max: float = 1.45
    pull_scale_gain: float = 1.5
    pull_keep_radius_px: float = 130.0


@dataclass(slots=True)
class ShapesConfig:
    """3D shapes settings."""
    sphere_rings: int = 10
    sphere_segments: int = 16
    sphere_color: tuple = (180, 100, 255)
    pyramid_color: tuple = (160, 220, 200)
    pyramid_radius_initial: int = 80
    spawn_min_dist_mult: float = 2.0


@dataclass(slots=True)
class PhysicsConfig:
    """Physics simulation settings."""
    # Per-frame divisor towards the target (shape += delta / lissage).
    lissage: float = 6.0
    # Global time scale for auto-rotation speeds.
    rotation_auto_sphere: float = 0.015
    rotation_auto_pyramid_x: float = 0.008
    rotation_auto_pyramid_y: float = 0.012
    # Grab & drag
    grab_range_mult: float = 1.8
    drag_force: float = 0.12
    # Pinch-to-scale
    scale_min: float = 0.4
    scale_max: float = 3.0
    # Radius bounds (applied on read + write via Shape3D.radius property)
    radius_min: int = 30
    radius_max: int = 360


@dataclass(slots=True)
class VisualsConfig:
    """Visual rendering settings."""
    cam_dim: float = 0.18
    bloom_strength: float = 0.55
    bloom_kernel: int = 21
    bloom_sigma: float = 0.0
    td_white: tuple = (1.00, 1.00, 1.00)
    td_cyan: tuple = (0.85, 0.95, 0.60)
    td_blue: tuple = (0.55, 0.40, 0.15)
    td_dim: tuple = (0.12, 0.10, 0.04)
    bg_tint: tuple = (0.05, 0.05, 0.08)


@dataclass(slots=True)
class GlobConfig:
    """Glob metal simulation settings."""
    sim_scale: int = 4
    n_blobs: int = 3
    blob_r_min: int = 25
    blob_r_max: int = 55
    meta_threshold: float = 0.55
    rim_band: float = 0.12
    blob_max_count: int = 8
    split_cooldown: float = 0.25
    friction: float = 0.98
    wall_bounce: float = 0.7
    hand_push_radius: int = 140
    hand_push_force: float = 0.35
    hand_pull_force: float = 0.25
    blob_repulsion: float = 0.08
    blob_attract: float = 0.04
    speed_max: float = 12.0
    gravity: float = 0.15
    rim_color: tuple = (0.85, 0.95, 0.60)
    fill_color: tuple = (0.55, 0.40, 0.15)
    sigil_color: tuple = (1.00, 1.00, 1.00)
    spec_shininess: float = 30.0
    spec_strength: float = 0.45
    body_depth: float = 0.35
    body_strength: float = 0.15
    curv_scale: float = 1.8
    curv_min: float = 0.6
    curv_max: float = 1.8


@dataclass(slots=True)
class StartupConfig:
    """Startup calibration screen settings."""
    # Pause (live, countdown) shown between calibration steps so the
    # user can relax their hand before the next prompt.
    pause_between_steps_s: float = 0.3
    # How many frames to hold a gesture before it counts as "detected"
    # during the calibration sampling phase.
    hold_frames: int = 8
    # How many frames of the required gesture we need to confirm the step.
    confirm_frames: int = 8
    # Font scales
    title_scale: float = 0.65
    step_scale: float = 0.45
    hint_scale: float = 0.35
    # Prompt timeout (seconds) — 0 = no timeout
    prompt_timeout_s: float = 30.0


@dataclass(slots=True)
class Config:
    """Main configuration container with all settings."""
    camera: CameraConfig = field(default_factory=CameraConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    smoothing: SmoothingConfig = field(default_factory=SmoothingConfig)
    hand: HandConfig = field(default_factory=HandConfig)
    hand_calib: HandCalibConfig = field(default_factory=HandCalibConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    mouse: MouseConfig = field(default_factory=MouseConfig)
    menu: MenuConfig = field(default_factory=MenuConfig)
    shapes: ShapesConfig = field(default_factory=ShapesConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    visuals: VisualsConfig = field(default_factory=VisualsConfig)
    glob: GlobConfig = field(default_factory=GlobConfig)
    startup: StartupConfig = field(default_factory=StartupConfig)

    # Settings file path
    SETTINGS_PATH: ClassVar[Path] = Path.home() / ".config" / "computer-vision" / "settings.json"

    def to_dict(self) -> dict:
        """Serialize to dictionary for JSON storage."""
        return {
            "camera": asdict(self.camera),
            "detection": asdict(self.detection),
            "smoothing": asdict(self.smoothing),
            "hand": asdict(self.hand),
            "hand_calib": asdict(self.hand_calib),
            "gesture": asdict(self.gesture),
            "mouse": asdict(self.mouse),
            "menu": asdict(self.menu),
            "shapes": asdict(self.shapes),
            "physics": asdict(self.physics),
            "visuals": asdict(self.visuals),
            "glob": asdict(self.glob),
            "startup": asdict(self.startup),
        }

    @staticmethod
    def _validate_section(data: dict, schema: dict, kind: str):
        _DROP = object()
        if kind == "int":
            if isinstance(data, bool) or not isinstance(data, (int, float)):
                return _DROP
            return int(data)
        if kind == "float":
            if isinstance(data, bool) or not isinstance(data, (int, float)):
                return _DROP
            return float(data)
        if kind == "bool":
            if not isinstance(data, bool):
                return _DROP
            return data
        if kind == "tuple_int":
            if not isinstance(data, (list, tuple)) or len(data) != 3:
                return _DROP
            vals = []
            for c in data:
                if isinstance(c, bool) or not isinstance(c, (int, float)):
                    return _DROP
                vals.append(int(min(max(c, 0), 255)))
            return tuple(vals)
        if kind == "tuple_float":
            if not isinstance(data, (list, tuple)) or len(data) != 3:
                return _DROP
            vals_f: list[float] = []
            for c in data:
                if isinstance(c, bool) or not isinstance(c, (int, float)):
                    return _DROP
                vals_f.append(float(min(max(float(c), 0.0), 2.0)))
            return tuple(vals_f)
        return _DROP

    @classmethod
    def from_dict(cls, data: dict) -> "Config":
        """Create Config from dictionary.

        Accepts the legacy ``"cam"`` section name (pre-crouton) as an
        alias for ``"camera"`` so older user files keep working.
        Unknown keys/sections are ignored.
        """
        if not isinstance(data, dict):
            return cls()
        data = dict(data)
        if "cam" in data and "camera" not in data:
            data["camera"] = data.pop("cam")

        cfg = cls()

        # camera
        cam_data = data.get("camera", {})
        if isinstance(cam_data, dict):
            for k, v in cam_data.items():
                if hasattr(cfg.camera, k):
                    kind = type(getattr(cfg.camera, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.camera, k, val)

        # detection
        det_data = data.get("detection", {})
        if isinstance(det_data, dict):
            for k, v in det_data.items():
                if hasattr(cfg.detection, k):
                    kind = type(getattr(cfg.detection, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.detection, k, val)

        # smoothing
        sm_data = data.get("smoothing", {})
        if isinstance(sm_data, dict):
            for k, v in sm_data.items():
                if hasattr(cfg.smoothing, k):
                    kind = type(getattr(cfg.smoothing, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.smoothing, k, val)

        # hand
        hand_data = data.get("hand", {})
        if isinstance(hand_data, dict):
            for k, v in hand_data.items():
                if hasattr(cfg.hand, k):
                    kind = type(getattr(cfg.hand, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.hand, k, val)

        # hand_calib
        hc_data = data.get("hand_calib", {})
        if isinstance(hc_data, dict):
            for k, v in hc_data.items():
                if hasattr(cfg.hand_calib, k):
                    kind = type(getattr(cfg.hand_calib, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.hand_calib, k, val)

        # gesture
        gest_data = data.get("gesture", {})
        if isinstance(gest_data, dict):
            for k, v in gest_data.items():
                if hasattr(cfg.gesture, k):
                    kind = type(getattr(cfg.gesture, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.gesture, k, val)

        # mouse
        mouse_data = data.get("mouse", {})
        if isinstance(mouse_data, dict):
            for k, v in mouse_data.items():
                if hasattr(cfg.mouse, k):
                    kind = type(getattr(cfg.mouse, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.mouse, k, val)

        # menu
        menu_data = data.get("menu", {})
        if isinstance(menu_data, dict):
            for k, v in menu_data.items():
                if hasattr(cfg.menu, k):
                    kind = type(getattr(cfg.menu, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.menu, k, val)

        # shapes
        shapes_data = data.get("shapes", {})
        if isinstance(shapes_data, dict):
            for k, v in shapes_data.items():
                if hasattr(cfg.shapes, k):
                    kind = type(getattr(cfg.shapes, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.shapes, k, val)

        # physics
        phys_data = data.get("physics", {})
        if isinstance(phys_data, dict):
            for k, v in phys_data.items():
                if hasattr(cfg.physics, k):
                    kind = type(getattr(cfg.physics, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.physics, k, val)

        # visuals
        vis_data = data.get("visuals", {})
        if isinstance(vis_data, dict):
            for k, v in vis_data.items():
                if hasattr(cfg.visuals, k):
                    kind = type(getattr(cfg.visuals, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.visuals, k, val)

        # glob
        glob_data = data.get("glob", {})
        if isinstance(glob_data, dict):
            for k, v in glob_data.items():
                if hasattr(cfg.glob, k):
                    kind = type(getattr(cfg.glob, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.glob, k, val)

        # startup
        start_data = data.get("startup", {})
        if isinstance(start_data, dict):
            for k, v in start_data.items():
                if hasattr(cfg.startup, k):
                    kind = type(getattr(cfg.startup, k)).__name__.lower()
                    kind = "int" if "int" in kind else "float" if "float" in kind else "bool"
                    val = cls._validate_section(v, None, kind)
                    if val is not object():
                        setattr(cfg.startup, k, val)

        return cfg

    def save(self) -> Path:
        """Save configuration to settings file."""
        self.SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        self.SETTINGS_PATH.write_text(json.dumps(self.to_dict(), indent=2))
        return self.SETTINGS_PATH

    @classmethod
    def load(cls) -> "Config":
        """Load configuration from settings file."""
        if not cls.SETTINGS_PATH.exists():
            return cls()
        try:
            data = json.loads(cls.SETTINGS_PATH.read_text())
            return cls.from_dict(data)
        except (json.JSONDecodeError, OSError) as e:
            print(f"[config] could not read {cls.SETTINGS_PATH}: {e} — using defaults")
            return cls()


config = Config.load()