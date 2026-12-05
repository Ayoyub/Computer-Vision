"""glob_metal.py — TouchDesigner-style Liquid Metal Metaball Glob
════════════════════════════════════════════════════════════════
Pure signal, pure bloom. No chrome LUT, no decoration.
The isosurface rim IS the light source — everything else is dark.

Pipeline:
  field   = Σ r²/d²  at 1/4 resolution
  grad    = ∇field  → surface normals + signed distance
  body    = subsurface depth cue  (thick = warm fill)
  spec    = directional glint     (fixed screen-space light)
  rim     = |∇field| band × curvature response  → this is the emission
  interior = field >> threshold → very dim fill
  bloomed = gaussian_blur(emission, sim-res) * strength  → upscale
  display = cam * CAM_DIM  +  bloomed   (additive)

Zero new dependencies — numpy + opencv only.
"""
import math

import cv2
import numpy as np

from src.core.config import config
from src.input.gestures import HoldDetector, both_fists_now, draw_double_fist_hint
import src.render.td_render as td


# These are import-time snapshots. New code should read config.* directly.
# sync_glob_params() refreshes these for backward-compatible callers.
SIM_SCALE = config.glob.sim_scale
DISPLAY_W = config.camera.display_w
DISPLAY_H = config.camera.display_h
SIM_W = DISPLAY_W // SIM_SCALE
SIM_H = DISPLAY_H // SIM_SCALE
CAM_W = config.camera.detect_w
CAM_H = config.camera.detect_h

# Metaball parameters (from config)
N_BLOBS = config.glob.n_blobs
BLOB_R_MIN = config.glob.blob_r_min
BLOB_R_MAX = config.glob.blob_r_max
META_THRESHOLD = config.glob.meta_threshold
RIM_BAND = config.glob.rim_band
BLOB_MAX_COUNT = config.glob.blob_max_count
SPLIT_CD = config.glob.split_cooldown

# Physics (from config)
FRICTION = config.glob.friction
WALL_BOUNCE = config.glob.wall_bounce
HAND_PUSH_RADIUS = config.glob.hand_push_radius
HAND_PUSH_FORCE = config.glob.hand_push_force
HAND_PULL_FORCE = config.glob.hand_pull_force
BLOB_REPULSION = config.glob.blob_repulsion
BLOB_ATTRACT = config.glob.blob_attract
SPEED_MAX = config.glob.speed_max
GRAVITY = config.glob.gravity

# TD colour palette for the glob (from config)
GLOB_RIM_COLOR = np.array(config.glob.rim_color, np.float32)
GLOB_FILL_COLOR = np.array(config.glob.fill_color, np.float32)
GLOB_SIGIL_COL = np.array(config.glob.sigil_color, np.float32)

# Shader constants (from config)
SPEC_SHININESS = config.glob.spec_shininess
SPEC_STRENGTH = config.glob.spec_strength
BODY_DEPTH = config.glob.body_depth
BODY_STRENGTH = config.glob.body_strength
CURV_SCALE = config.glob.curv_scale
CURV_MIN = config.glob.curv_min
CURV_MAX = config.glob.curv_max

# Fixed screen-space light direction (top-left, y-down)
_LIGHT = np.array((-0.45, -0.89), np.float32)

# Pre-computed coordinate grids
_YY, _XX = np.mgrid[0:SIM_H, 0:SIM_W].astype(np.float32)


def sync_glob_params(detect_w=None, detect_h=None, display_w=None, display_h=None) -> None:
    """Re-read glob/camera parameters from config into module globals.

    Call at mode entry so a hi-res detection benchmark or a display
    change since import is honoured. Rebuilds the mgrid when the sim
    size changed.

    Kept for backward compatibility. New code reads config.* directly.
    """
    global SIM_SCALE, DISPLAY_W, DISPLAY_H, SIM_W, SIM_H, CAM_W, CAM_H
    global N_BLOBS, BLOB_R_MIN, BLOB_R_MAX, META_THRESHOLD, RIM_BAND
    global BLOB_MAX_COUNT, SPLIT_CD, FRICTION, WALL_BOUNCE
    global HAND_PUSH_RADIUS, HAND_PUSH_FORCE, HAND_PULL_FORCE
    global BLOB_REPULSION, BLOB_ATTRACT, SPEED_MAX, GRAVITY
    global GLOB_RIM_COLOR, GLOB_FILL_COLOR, GLOB_SIGIL_COL
    global SPEC_SHININESS, SPEC_STRENGTH, BODY_DEPTH, BODY_STRENGTH
    global CURV_SCALE, CURV_MIN, CURV_MAX, _YY, _XX

    SIM_SCALE = config.glob.sim_scale
    DISPLAY_W = display_w or config.camera.display_w
    DISPLAY_H = display_h or config.camera.display_h
    SIM_W = DISPLAY_W // SIM_SCALE
    SIM_H = DISPLAY_H // SIM_SCALE
    CAM_W = detect_w or config.camera.detect_w
    CAM_H = detect_h or config.camera.detect_h

    N_BLOBS = config.glob.n_blobs
    BLOB_R_MIN = config.glob.blob_r_min
    BLOB_R_MAX = config.glob.blob_r_max
    META_THRESHOLD = config.glob.meta_threshold
    RIM_BAND = config.glob.rim_band
    BLOB_MAX_COUNT = config.glob.blob_max_count
    SPLIT_CD = config.glob.split_cooldown

    FRICTION = config.glob.friction
    WALL_BOUNCE = config.glob.wall_bounce
    HAND_PUSH_RADIUS = config.glob.hand_push_radius
    HAND_PUSH_FORCE = config.glob.hand_push_force
    HAND_PULL_FORCE = config.glob.hand_pull_force
    BLOB_REPULSION = config.glob.blob_repulsion
    BLOB_ATTRACT = config.glob.blob_attract
    SPEED_MAX = config.glob.speed_max
    GRAVITY = config.glob.gravity

    GLOB_RIM_COLOR = np.array(config.glob.rim_color, np.float32)
    GLOB_FILL_COLOR = np.array(config.glob.fill_color, np.float32)
    GLOB_SIGIL_COL = np.array(config.glob.sigil_color, np.float32)

    SPEC_SHININESS = config.glob.spec_shininess
    SPEC_STRENGTH = config.glob.spec_strength
    BODY_DEPTH = config.glob.body_depth
    BODY_STRENGTH = config.glob.body_strength
    CURV_SCALE = config.glob.curv_scale
    CURV_MIN = config.glob.curv_min
    CURV_MAX = config.glob.curv_max

    global _YY, _XX
    _YY, _XX = np.mgrid[0:SIM_H, 0:SIM_W].astype(np.float32)


class Blob:
    """Single metaball with physics."""

    def __init__(self, x, y, r):
        self.x = x
        self.y = y
        self.r = r
        self.vx = 0.0
        self.vy = 0.0

    def step(self, dt: float = 1.0):
        self.x += self.vx * dt
        self.y += self.vy * dt
        self.vx *= FRICTION
        self.vy *= FRICTION
        self.vy += GRAVITY * dt

        # Wall bounce
        if self.x - self.r < 0:
            self.x = self.r
            self.vx *= -WALL_BOUNCE
        elif self.x + self.r > SIM_W:
            self.x = SIM_W - self.r
            self.vx *= -WALL_BOUNCE
        if self.y - self.r < 0:
            self.y = self.r
            self.vy *= -WALL_BOUNCE
        elif self.y + self.r > SIM_H:
            self.y = SIM_H - self.r
            self.vy *= -WALL_BOUNCE

        # Speed clamp
        speed = math.hypot(self.vx, self.vy)
        if speed > SPEED_MAX:
            self.vx = self.vx / speed * SPEED_MAX
            self.vy = self.vy / speed * SPEED_MAX


class GlobState:
    """Glob mode state."""

    def __init__(self):
        self.blobs = []
        self.split_cd = 0.0
        self.hold = HoldDetector()

    def reset(self):
        self.blobs = []
        self.split_cd = 0.0
        # Spawn initial blobs
        for _ in range(N_BLOBS):
            r = np.random.uniform(BLOB_R_MIN, BLOB_R_MAX)
            x = np.random.uniform(r, SIM_W - r)
            y = np.random.uniform(r, SIM_H - r)
            self.blobs.append(Blob(x, y, r))

    def step(self, hands, dt: float = 1.0):
        if self.split_cd > 0:
            self.split_cd -= dt

        # Hand interaction
        for h in hands:
            if 'points' not in h:
                continue
            wrist = h['points'][0]
            hx, hy = wrist[0] / SIM_SCALE, wrist[1] / SIM_SCALE

            # Push/pull
            for b in self.blobs:
                dx = b.x - hx
                dy = b.y - hy
                dist = math.hypot(dx, dy)
                if dist < HAND_PUSH_RADIUS and dist > 1:
                    force = HAND_PUSH_FORCE * (1 - dist / HAND_PUSH_RADIUS)
                    b.vx += force * dx / dist
                    b.vy += force * dy / dist

            # Pinch pulls
            if h.get('gestures', {}).get('pinch', False):
                for b in self.blobs:
                    dx = hx - b.x
                    dy = hy - b.y
                    dist = math.hypot(dx, dy)
                    if dist > 1:
                        force = HAND_PULL_FORCE / (dist * 0.5 + 1)
                        b.vx += force * dx / dist
                        b.vy += force * dy / dist

        # Blob-blob forces
        for i, b1 in enumerate(self.blobs):
            for b2 in self.blobs[i+1:]:
                dx = b2.x - b1.x
                dy = b2.y - b1.y
                dist = math.hypot(dx, dy)
                min_dist = b1.r + b2.r
                if dist < min_dist and dist > 1:
                    # Repulsion
                    force = BLOB_REPULSION * (min_dist - dist) / dist
                    b1.vx -= force * dx
                    b1.vy -= force * dy
                    b2.vx += force * dx
                    b2.vy += force * dy
                elif dist < min_dist * 2:
                    # Weak attraction
                    force = BLOB_ATTRACT / (dist + 1)
                    b1.vx += force * dx
                    b1.vy += force * dy
                    b2.vx -= force * dx
                    b2.vy -= force * dy

        # Step all blobs
        for b in self.blobs:
            b.step(dt)

        # Split large blobs
        if len(self.blobs) < BLOB_MAX_COUNT and self.split_cd <= 0:
            for b in list(self.blobs):
                if b.r > BLOB_R_MAX and np.random.random() < 0.02:
                    # Split
                    new_r = b.r / 1.4
                    b.r = new_r
                    angle = np.random.uniform(0, 2 * math.pi)
                    nx = b.x + math.cos(angle) * new_r
                    ny = b.y + math.sin(angle) * new_r
                    if new_r < nx < SIM_W - new_r and new_r < ny < SIM_H - new_r:
                        self.blobs.append(Blob(nx, ny, new_r))
                        self.split_cd = SPLIT_CD
                        break


def _compute_field(blobs):
    """Compute metaball field at sim resolution."""
    field = np.zeros((SIM_H, SIM_W), np.float32)
    for b in blobs:
        dx = _XX - b.x
        dy = _YY - b.y
        dist2 = dx * dx + dy * dy
        field += (b.r * b.r) / (dist2 + 1e-4)
    return field


def _render_glob(field, display):
    """Render glob to display using TD pipeline."""
    h, w = display.shape[:2]

    # Gradient for normals and SDF
    gy, gx = np.gradient(field)
    grad_mag = np.hypot(gx, gy)

    # Signed distance approximation
    sdf = (META_THRESHOLD - field) / (grad_mag + 1e-4)

    # Rim band
    rim_mask = (np.abs(sdf) < RIM_BAND).astype(np.float32)

    # Curvature (Laplacian of field)
    gyy, gxx = np.gradient(grad_mag)
    curv = np.abs(gxx + gyy)

    # Emission components
    emission = np.zeros((SIM_H, SIM_W, 3), np.float32)

    # Rim — the main light source
    rim_strength = rim_mask * np.clip(curv * CURV_SCALE, CURV_MIN, CURV_MAX)
    for c in range(3):
        emission[:, :, c] = GLOB_RIM_COLOR[c] * rim_strength

    # Interior fill
    interior = (field > META_THRESHOLD * 1.5).astype(np.float32)
    for c in range(3):
        emission[:, :, c] += GLOB_FILL_COLOR[c] * interior * BODY_STRENGTH

    # Specular glint
    nx = -gx / (grad_mag + 1e-4)
    ny = -gy / (grad_mag + 1e-4)
    ndotl = np.clip(nx * _LIGHT[0] + ny * _LIGHT[1], 0, 1)
    spec = np.power(ndotl, SPEC_SHININESS) * rim_mask * SPEC_STRENGTH
    for c in range(3):
        emission[:, :, c] += GLOB_SIGIL_COL[c] * spec

    # Bloom at sim resolution
    k = 7
    sig = k / 6.0
    blur = cv2.GaussianBlur(emission, (k, k), sig)
    bloomed = emission + blur * config.visuals.bloom_strength

    # Upscale to display
    bloomed_up = cv2.resize(bloomed, (w, h), interpolation=cv2.INTER_LINEAR)

    # Composite
    display_f = display.astype(np.float32) / 255.0
    display_f *= config.visuals.cam_dim
    np.clip(display_f + bloomed_up, 0, 1, out=display_f)
    display[:] = (display_f * 255).astype(np.uint8)


_glob_state = GlobState()


def run_glob_mode(state, frame, hand_data, display):
    """Main glob mode update."""
    global _glob_state

    if not state.shapes_active:
        _glob_state.reset()
        state.shapes_active = True

    _glob_state.step(hand_data)
    _render_glob(_compute_field(_glob_state.blobs), display)

    # Draw HUD
    from src.ui.menu import draw_hud
    draw_hud(display, state.mode)

    # Draw double-fist hint
    draw_double_fist_hint(display, _glob_state.hold._counter / max(1, _glob_state.hold.min_frames))