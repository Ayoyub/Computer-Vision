"""3D wireframe shapes with physics and TouchDesigner-style rendering."""
import math
import cv2
import numpy as np

from src.core.config import config
from src.render import td
from src.render.td_render import _draw_td_wireframe, _rot_matrices


# (colour palettes live in td_render._TD_PALETTES; wireframe jobs pass palette='sphere'/'pyramid')


def _clamp_radius(value: float) -> float:
    """Clamp *value* to the live physics radius bounds.

    The renderer and grab test both derive extents from Shape3D.radius
    (projection scales by radius; grab range is radius * grab_range_mult),
    so an unclamped radius would mirror (negative), blow off-screen
    (huge), or crash int() projection (NaN/inf). Bounds are read live
    from config so settings edits apply without restart.
    """
    lo = float(config.physics.radius_min)
    hi = float(config.physics.radius_max)
    if lo > hi:
        lo, hi = hi, lo
    try:
        r = float(value)
    except (TypeError, ValueError, OverflowError):
        return lo
    if not math.isfinite(r):
        return lo
    return min(max(r, lo), hi)


def _clamp_nonnegative(value: float) -> float:
    """Finite, >= 0 version of *value* (for pinch-distance state)."""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    if not math.isfinite(v):
        return 0.0
    return max(v, 0.0)


class Shape3D:
    """Base class for 3D shapes with physics and rendering."""

    def __init__(self, x: float, y: float, radius: float, color: tuple):
        self.x = float(x)
        self.y = float(y)
        self._radius = _clamp_radius(radius)
        self.color = color
        self.vx = self.vy = 0.0
        self.angle_x = self.angle_y = 0.0
        self.pinches: list[tuple[float, float, bool]] = []  # list of (px, py, is_fist)
        self.locked_hand_id = None
        self.is_two_handed = False
        self.is_grabbed_single = False
        self.is_rotating_manually = False
        self._initial_radius = self._radius
        self._initial_pinch_dist = 0.0
        self.two_hand_offset = (0.0, 0.0)
        self.drag_offset = (0.0, 0.0)
        self.last_pinch_pos = (0.0, 0.0)
        self.pinch_count = 0
        self.last_pinch_time = 0.0
        self.was_pinched_last_frame = False
        self.to_delete = False
        self.rotation_speed_mult = 1.0

    # Radius is always within the live physics bounds, so the projected
    # wireframe and the grab range (radius * grab_range_mult) can never
    # disagree or escape the frame. The getter re-clamps so a bounds
    # change in settings takes effect on the next read without a write.
    @property
    def radius(self) -> float:
        return _clamp_radius(self._radius)

    @radius.setter
    def radius(self, value: float) -> None:
        self._radius = _clamp_radius(value)

    @property
    def initial_radius(self) -> float:
        return _clamp_radius(self._initial_radius)

    @initial_radius.setter
    def initial_radius(self, value: float) -> None:
        self._initial_radius = _clamp_radius(value)

    @property
    def initial_pinch_dist(self) -> float:
        return _clamp_nonnegative(self._initial_pinch_dist)

    @initial_pinch_dist.setter
    def initial_pinch_dist(self, value: float) -> None:
        self._initial_pinch_dist = _clamp_nonnegative(value)

    def is_grabbed(self) -> bool:
        """True while any hand holds this shape (fist or pinch).

        locked_hand_id alone is not enough: a plain pinch (including
        two-hand pinch resize) never sets it, so gating auto-rotation
        on it alone lets the shape spin while being resized.
        """
        return (self.locked_hand_id is not None
                or bool(self.pinches)
                or self.is_grabbed_single
                or self.is_two_handed)

    def draw(self, img: np.ndarray) -> None:
        raise NotImplementedError


class MatrixSphere3D(Shape3D):
    """3D wireframe sphere."""

    def __init__(self, x: float, y: float, radius: float):
        super().__init__(x, y, radius, config.shapes.sphere_color)
        self._build(config.shapes.sphere_rings, config.shapes.sphere_segments)

    def _build(self, rings: int, segments: int) -> None:
        nodes = []
        for i in range(rings + 1):
            phi = (i / rings) * math.pi
            for j in range(segments):
                theta = (j / segments) * 2 * math.pi
                nodes.append([
                    math.sin(phi) * math.cos(theta),
                    math.cos(phi),
                    math.sin(phi) * math.sin(theta),
                ])
        self.nodes = np.array(nodes)
        self.edges = []
        for i in range(rings):
            for j in range(segments):
                c = i * segments + j
                self.edges.append((c, i * segments + (j + 1) % segments))
                self.edges.append((c, (i + 1) * segments + j))

    def draw(self, img: np.ndarray) -> None:
        if not self.is_grabbed():
            spd = config.physics.rotation_auto_sphere * self.rotation_speed_mult
            self.angle_y += spd
            self.angle_x += spd
        R = _rot_matrices(self.angle_x, self.angle_y)
        rotated = self.nodes @ R.T
        # Snapshot once per frame: the wireframe extent is exactly radius
        # on each side of the centre (spread maps 1:1 to visual size).
        radius = self.radius
        proj = [(int(nx * radius + self.x), int(ny * radius + self.y))
                for nx, ny, _ in rotated]
        depths = [nz for _, _, nz in rotated]
        _draw_td_wireframe(img, proj, depths, self.edges,
                           node_r=2, grabbed=bool(self.pinches), palette='sphere')


class MatrixPyramid3D(Shape3D):
    EDGES = [(0, 1), (0, 2), (0, 3), (1, 2), (2, 3), (3, 1)]

    def __init__(self, x: float, y: float, radius: float):
        super().__init__(x, y, radius, config.shapes.pyramid_color)
        self.nodes = np.array([
            (0, -1, 0), (-0.866, 0.5, -0.5),
            (0.866, 0.5, -0.5), (0, 0.5, 1)
        ], dtype=float)
        self.edges = list(self.EDGES)

    def draw(self, img: np.ndarray) -> None:
        if not self.is_grabbed():
            self.angle_y += config.physics.rotation_auto_pyramid_y * self.rotation_speed_mult
            self.angle_x += config.physics.rotation_auto_pyramid_x * self.rotation_speed_mult
        R = _rot_matrices(self.angle_x, self.angle_y)
        rotated = self.nodes @ R.T
        # Snapshot once per frame: the wireframe extent is exactly radius
        # on each side of the centre (spread maps 1:1 to visual size).
        radius = self.radius
        proj = [(int(nx * radius + self.x), int(ny * radius + self.y))
                for nx, ny, _ in rotated]
        depths = [nz for _, _, nz in rotated]
        _draw_td_wireframe(img, proj, depths, self.edges,
                           node_r=4, grabbed=bool(self.pinches), palette='pyramid')