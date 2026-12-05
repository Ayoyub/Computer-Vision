"""Design tokens for the Computer-Vision overlays.

Three layers (design-system: primitive -> semantic -> component):

  primitive   raw values — the TouchDesigner ink set and spacing scale
  semantic    purpose aliases — surface / text / accent / status in BGR
              (uint8 for direct cv2 drawing) and float (0..1 emission)
  component   per-widget resolutions used by menu / startup / modes

The dark ground is a decision, not a default: the canvas is a live
camera that is deliberately dimmed, so light ink is the legible figure.
Antislop dose caps are honoured — the cyan accent lands on ONE element
at a time (hot carousel item / pinch ring / primary CTA); everything
else stays matte. Radii are a small deliberate set (6 panel, 8 pill,
circle for carousel items by geometry).
"""

from __future__ import annotations

# Primitive — TD ink set (float 0..1, BGR order for OpenCV).
C_INK = (1.00, 1.00, 1.00)        # warm white
C_CYAN = (0.85, 0.95, 0.60)       # signature accent (glob rim material)
C_BLUE = (0.55, 0.40, 0.15)       # deep structure
C_DIM = (0.12, 0.10, 0.04)        # far / inactive

# Spacing scale — multiples of 8 (eat the "invented 13px" problem).
S1, S2, S3, S4 = 8, 12, 16, 24

# Radii.
R_PANEL = 6
R_PILL = 8

# Type scale — Hershey scales (font = FONT_HERSHEY_SIMPLEX everywhere).
T_TITLE = 0.52
T_HEADING = 0.44
T_BODY = 0.36
T_CAPTION = 0.30
THIN, BOLD = 1, 2

# Semantic (BGR uint8 — what cv2 draws directly)
S = {
    "surface": (10, 10, 10),
    "surface_hi": (18, 20, 28),
    "border": (60, 60, 60),
    "border_soft": (44, 44, 44),
    "text": (220, 227, 220),       # #DCE3F0-ish
    "text_dim": (138, 147, 168),   # lifted for WCAG 4.5:1 on surface
    "text_faint": (90, 90, 90),
    "accent": (153, 242, 94),      # #5EF299-ish success / active
    "accent_cyan": (105, 242, 217),
    "accent_blue": (255, 200, 180),
    "amber": (102, 209, 255),      # #FFD166 in RGB
    "danger": (80, 80, 255),
    "ok": (120, 242, 114),
}

# Float emission equivalents (0..1) for the TD pipeline.
F = {
    "white": (1.00, 1.00, 1.00),
    "cyan": (0.85, 0.95, 0.60),
    "blue": (0.55, 0.40, 0.15),
    "dim": (0.12, 0.10, 0.04),
}

# Mode accent — one colour per mode so wayfinding ("where am I?") is
# answerable at a glance. Values are BGR uint8.
MODE_COLORS = {
    "menu": (255, 180, 180),
    "shapes": (100, 200, 255),
    "mouse": (255, 200, 100),
    "glob": (200, 255, 100),
}

# Component
HUD_W, HUD_LINE_H, HUD_PAD = 196, 15, 10
HINT_Y_OFFSET = 18
CAROUSEL_MIN_SCALE = 0.5
CAROUSEL_FRONT_ANGLE = 270
CAROUSEL_RADIUS_X_MULT = 1.2
CAROUSEL_RADIUS_Z_MULT = 0.8

# Pull-to-select affordance — the ring belongs to the hot ball, it is
# not a second accent. Pad/thickness keep it off the ball edge at any
# scale; gain makes hand-scale growth visible (was 0.9: threshold
# reached only ~29% growth, easy to miss on a dimmed camera).
PULL_RING_PAD = 8
PULL_RING_THICK = 3
PULL_SCALE_MIN = 0.85
PULL_SCALE_MAX = 1.45
PULL_SCALE_GAIN = 1.5

# Two-hand resize affordance — same dose as pull: white grab ring +
# numeric percent on a dot+label pill (never colour-only). Bar geometry
# keeps the pinch distance readable at any shape scale; fill reuses the
# semantic `ok` already used for active pinch pills (no second accent).
RESIZE_RING_PAD = 8
RESIZE_RING_THICK = 3
RESIZE_BAR_W = 120
RESIZE_BAR_H = 6
RESIZE_BAR_GAP = 10

# Copy — sentence case (DESIGN.md §2). Central so menu + modes share it.
HINT_TWO_PINCH_RESIZE = "two pinches to resize"
HINT_RESIZE_GRABBED = "grabbed, two pinches to resize"


def bgr(token: str) -> tuple:
    """Return the BGR tuple for a semantic token."""
    return S[token]


def fvec(token: str) -> tuple:
    """Return the float vec3 for a primitive ink token."""
    return F[token]


def hex_color(token: str) -> str:
    """Return the hex color string (e.g. '#RRGGBB') for a semantic token.

    Converts from BGR uint8 tuple to tkinter-compatible hex string.
    """
    b, g, r = S[token]
    return f"#{r:02x}{g:02x}{b:02x}"