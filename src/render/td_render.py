"""TouchDesigner-style bloom render pipeline.
Core idea:
  Everything drawn on float32 black emission layer.
  Gaussian blur creates glow/bloom.
  Additive composite onto darkened camera feed.
  result = cam * CAM_DIM + emission + blur(emission) * BLOOM_STRENGTH
"""
import cv2
import math
import numpy as np
from src.core.config import config


# Back-compat snapshots (kept for existing importers / tests). Live readers
# below use config.visuals.* at call time so settings changes apply without
# a restart; sync_td_params() refreshes these names.
# New code should read config.visuals.* directly.
CAM_DIM = config.visuals.cam_dim
BLOOM_STRENGTH = config.visuals.bloom_strength
BLOOM_KERNEL = config.visuals.bloom_kernel
BLOOM_SIGMA = config.visuals.bloom_sigma

# Palette — one accent hue, varying luminosity (TD style)
# All in BGR float (0-1)
TD_WHITE = np.array(config.visuals.td_white, dtype=np.float32)
TD_CYAN = np.array(config.visuals.td_cyan, dtype=np.float32)
TD_BLUE = np.array(config.visuals.td_blue, dtype=np.float32)
TD_DIM = np.array(config.visuals.td_dim, dtype=np.float32)
BG_TINT = np.array(config.visuals.bg_tint, dtype=np.float32)


def _live_td_white() -> np.ndarray:
    return np.array(config.visuals.td_white, dtype=np.float32)


def _live_td_cyan() -> np.ndarray:
    return np.array(config.visuals.td_cyan, dtype=np.float32)


def sync_td_params() -> None:
    """Re-read visuals from config into the module constants.

    Kept for backward compatibility. New code reads config.visuals.* live.
    """
    global CAM_DIM, BLOOM_STRENGTH, BLOOM_KERNEL, BLOOM_SIGMA
    global TD_WHITE, TD_CYAN, TD_BLUE, TD_DIM, BG_TINT
    CAM_DIM = config.visuals.cam_dim
    BLOOM_STRENGTH = config.visuals.bloom_strength
    BLOOM_KERNEL = config.visuals.bloom_kernel
    BLOOM_SIGMA = config.visuals.bloom_sigma
    TD_WHITE = np.array(config.visuals.td_white, dtype=np.float32)
    TD_CYAN = np.array(config.visuals.td_cyan, dtype=np.float32)
    TD_BLUE = np.array(config.visuals.td_blue, dtype=np.float32)
    TD_DIM = np.array(config.visuals.td_dim, dtype=np.float32)
    BG_TINT = np.array(config.visuals.bg_tint, dtype=np.float32)


# Shape color palettes
_TD_PALETTES = {
    'sphere': {
        'edge_near': np.array([0.90, 0.95, 0.70], np.float32),
        'edge_far':  np.array([0.15, 0.22, 0.08], np.float32),
        'node_rim':  np.array([0.80, 0.90, 0.55], np.float32),
        'grabbed':   np.array([0.60, 1.00, 0.70], np.float32),
    },
    'pyramid': {
        'edge_near': np.array([0.95, 0.85, 0.60], np.float32),
        'edge_far':  np.array([0.10, 0.20, 0.15], np.float32),
        'node_rim':  np.array([0.85, 0.95, 0.65], np.float32),
        'grabbed':   np.array([0.70, 1.00, 0.80], np.float32),
    },
}


def make_emission(h: int, w: int) -> np.ndarray:
    return np.zeros((h, w, 3), dtype=np.float32)


def add_emission(dst: np.ndarray, src: np.ndarray,
                 cam_dim: float = CAM_DIM,
                 bloom_strength: float = BLOOM_STRENGTH,
                 bloom_kernel: int = BLOOM_KERNEL,
                 bloom_sigma: float = BLOOM_SIGMA) -> np.ndarray:
    """Composite emission layer onto destination (uint8 BGR frame)."""
    if src is None or src.size == 0:
        return dst
    # Darken camera
    dst_f = dst.astype(np.float32) / 255.0
    dst_f *= cam_dim
    # Bloom
    if bloom_strength > 0 and bloom_kernel > 0:
        k = bloom_kernel if bloom_kernel % 2 == 1 else bloom_kernel + 1
        sig = bloom_sigma if bloom_sigma > 0 else k / 6.0
        blur = cv2.GaussianBlur(src, (k, k), sig)
        src = src + blur * bloom_strength
    # Additive composite
    np.clip(dst_f + src, 0, 1, out=dst_f)
    dst[:] = (dst_f * 255).astype(np.uint8)
    return dst


def bloom(src: np.ndarray, strength: float = BLOOM_STRENGTH,
          kernel: int = BLOOM_KERNEL, sigma: float = BLOOM_SIGMA) -> np.ndarray:
    """Return blurred emission (for chaining)."""
    if strength <= 0 or kernel <= 0:
        return src
    k = kernel if kernel % 2 == 1 else kernel + 1
    sig = sigma if sigma > 0 else k / 6.0
    return cv2.GaussianBlur(src, (k, k), sig) * strength


def draw_line_em(em: np.ndarray, p1: tuple, p2: tuple,
                 color: np.ndarray | None = None, thickness: int = 1) -> None:
    """Draw line onto emission layer (color is float32 BGR 0-1)."""
    if color is None:
        color = _live_td_cyan()
    c = (float(color[0]), float(color[1]), float(color[2]))
    cv2.line(em, p1, p2, c, thickness, cv2.LINE_AA)


def draw_node_em(em: np.ndarray, pt: tuple, r: int = 2,
                 core: np.ndarray | None = None, rim: np.ndarray | None = None) -> None:
    """TD-style node: dark-punched circle with bright rim."""
    if core is None:
        core = _live_td_white()
    if rim is None:
        rim = _live_td_cyan()
    cx, cy = int(pt[0]), int(pt[1])
    # Rim
    cv2.circle(em, (cx, cy), r,
               (float(rim[0]), float(rim[1]), float(rim[2])),
               1, cv2.LINE_AA)
    # Core punch (black sink)
    cv2.circle(em, (cx, cy), max(1, r - 1), (0, 0, 0), -1, cv2.LINE_AA)
    # Catchlight
    if r >= 2:
        cv2.circle(em, (cx - 1, cy - 1), max(1, r // 2),
                   (float(core[0]), float(core[1]), float(core[2])), -1, cv2.LINE_AA)


def _rot_matrices(ax: float, ay: float) -> np.ndarray:
    """Combined rotation matrix for X then Y axis."""
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    return np.array([
        [cy, 0, sy],
        [sx * sy, cx, -sx * cy],
        [-cx * sy, sx, cx * cy],
    ], dtype=np.float32)


def _draw_td_wireframe(img: np.ndarray, proj: list[tuple], depths: list[float],
                       edges: list[tuple], node_r: int = 2, grabbed: bool = False,
                       palette: str = 'sphere') -> None:
    """Draw wireframe with depth-sorted edges and TD node style."""
    pal = _TD_PALETTES[palette]
    emission = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.float32)

    # Sort edges by average depth (far to near for painter's algorithm)
    edge_data = []
    for a, b in edges:
        if a < len(proj) and b < len(proj):
            z_avg = (depths[a] + depths[b]) / 2
            edge_data.append((z_avg, a, b))
    edge_data.sort(key=lambda x: x[0], reverse=True)

    for _, a, b in edge_data:
        color = pal['edge_near'] if (depths[a] + depths[b]) / 2 > 0 else pal['edge_far']
        if grabbed:
            color = pal['grabbed']
        draw_line_em(emission, proj[a], proj[b], color, 1)

    for i, pt in enumerate(proj):
        if i < len(depths):
            color = pal['grabbed'] if grabbed else pal['node_rim']
            draw_node_em(emission, pt, node_r, core=pal['edge_near'], rim=color)

    add_emission(img, emission, CAM_DIM, BLOOM_STRENGTH, BLOOM_KERNEL, BLOOM_SIGMA)


def draw_rounded_rect(img: np.ndarray, cx: int, cy: int, w: int, h: int,
                      radius: int, color: tuple, thickness: int = 2) -> None:
    """Draw rounded rectangle on uint8 image."""
    # Top edge
    cv2.line(img, (cx - w // 2 + radius, cy - h // 2),
             (cx + w // 2 - radius, cy - h // 2), color, thickness)
    # Bottom edge
    cv2.line(img, (cx - w // 2 + radius, cy + h // 2),
             (cx + w // 2 - radius, cy + h // 2), color, thickness)
    # Left edge
    cv2.line(img, (cx - w // 2, cy - h // 2 + radius),
             (cx - w // 2, cy + h // 2 - radius), color, thickness)
    # Right edge
    cv2.line(img, (cx + w // 2, cy - h // 2 + radius),
             (cx + w // 2, cy + h // 2 - radius), color, thickness)
    # Four corners
    cv2.ellipse(img, (cx - w // 2 + radius, cy - h // 2 + radius),
                (radius, radius), 180, 0, 90, color, thickness)
    cv2.ellipse(img, (cx + w // 2 - radius, cy - h // 2 + radius),
                (radius, radius), 270, 0, 90, color, thickness)
    cv2.ellipse(img, (cx - w // 2 + radius, cy + h // 2 - radius),
                (radius, radius), 90, 0, 90, color, thickness)
    cv2.ellipse(img, (cx + w // 2 - radius, cy + h // 2 - radius),
                (radius, radius), 0, 0, 90, color, thickness)


def draw_pill(img: np.ndarray, cx: int, cy: int, text: str,
              font_scale: float = 0.36, color: tuple = (255, 255, 255),
              dot_color: tuple | None = None, thickness: int = 1) -> tuple:
    """Draw a pill-shaped label with optional leading dot."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x = 12
    pad_y = 6
    r = th + pad_y
    w = tw + 2 * pad_x + (r if dot_color else 0)
    x = cx - w // 2
    y = cy - th // 2
    # Draw pill background
    cv2.rectangle(img, (x + r, y - pad_y), (x + w - r, y + th + pad_y), (20, 20, 30), -1)
    cv2.ellipse(img, (x + r, y + th // 2), (r, r), 90, 0, 180, (20, 20, 30), -1)
    cv2.ellipse(img, (x + w - r, y + th // 2), (r, r), 270, 0, 180, (20, 20, 30), -1)
    # Border
    cv2.rectangle(img, (x + r, y - pad_y), (x + w - r, y + th + pad_y), (60, 60, 60), 1)
    cv2.ellipse(img, (x + r, y + th // 2), (r, r), 90, 0, 180, (60, 60, 60), 1)
    cv2.ellipse(img, (x + w - r, y + th // 2), (r, r), 270, 0, 180, (60, 60, 60), 1)
    # Dot
    if dot_color:
        cv2.circle(img, (x + r, cy), 4, dot_color, -1)
        x += r
    # Text
    cv2.putText(img, text, (x + pad_x, cy + th // 2 - 1), font, font_scale, color, thickness, cv2.LINE_AA)
    return (w, th)


def text_w(text: str, font_scale: float = 0.36, thickness: int = 1) -> int:
    return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)[0][0]