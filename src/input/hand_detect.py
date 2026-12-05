"""MediaPipe hand detection with One Euro filter smoothing."""

import math
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from src.core.config import config
from src.utils.kalman import LandmarkSmoother

# Model URL and local path
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = str(Path(__file__).resolve().parents[2] / "hand_landmarker.task")

_landmarker = None
_landmarker_lock = threading.Lock()
_next_id_counter = 0
_states = {}
_states_lock = threading.Lock()


def _next_id() -> int:
    global _next_id_counter
    _next_id_counter += 1
    return _next_id_counter


def _ensure_model() -> None:
    """Download MediaPipe model if not present (project-root path).

    Downloads to a temp file in the same directory and atomically
    renames, so a partial download is never mistaken for a valid model.
    Verifies a minimum size and the .task ZIP magic.
    """
    mp = Path(MODEL_PATH)
    if mp.exists() and mp.stat().st_size > 0:
        return
    print(f"Downloading hand_landmarker.task to {MODEL_PATH} ...")
    tmp = mp.with_suffix(".part")
    try:
        with urllib.request.urlopen(MODEL_URL, timeout=30) as r, open(tmp, "wb") as f:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                f.write(chunk)
        if tmp.stat().st_size < 1_000_000:
            raise ValueError("downloaded model too small")
        with open(tmp, "rb") as f:
            header = f.read(8)
        # Google Cloud Storage sometimes prepends 2 null bytes before the ZIP magic.
        # Check for PK\003\004 at offset 0 or 2.
        if not (header[:4] == b"PK\x03\x04" or header[2:6] == b"PK\x03\x04"):
            raise ValueError(f"downloaded model has unexpected header: {header[:8].hex()}")
        # If magic is at offset 2, strip the first 2 bytes.
        if header[2:6] == b"PK\x03\x04":
            with open(tmp, "rb") as f:
                data = f.read()
            with open(tmp, "wb") as f:
                f.write(data[2:])
        tmp.replace(mp)
        print("Download complete.")
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


def get_landmarker():
    """Get or create the MediaPipe HandLandmarker (thread-safe singleton)."""
    global _landmarker
    if _landmarker is not None:
        return _landmarker
    with _landmarker_lock:
        if _landmarker is not None:
            return _landmarker
        _ensure_model()
        vision = mp.tasks.vision
        python = mp.tasks.python
        _landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=MODEL_PATH),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=config.detection.num_hands,
                min_hand_detection_confidence=config.detection.min_hand_detection_confidence,
                min_hand_presence_confidence=config.detection.min_hand_presence_confidence,
                min_tracking_confidence=config.detection.min_tracking_confidence,
            )
        )
        return _landmarker


# These names are kept for backward-compatible importers/tests. The detectors
# below read config.hand.* live at call time; sync_hand_params() refreshes
# these snapshots. New code should read config.hand.* directly.
_PINCH_ON = config.hand.pinch_ratio_on
_PINCH_OFF = config.hand.pinch_ratio_off
_FIST_TIP_MID = config.hand.fist_tip_mid_ratio
_FIST_FOLD_SCALE = config.hand.fist_fold_scale
_FIST_MIN_FOLDED = config.hand.fist_min_folded
_DEB_ON = config.hand.debounce_on
_DEB_OFF = config.hand.debounce_off
_WRIST_SEP = config.hand.min_wrist_separation
_PINCH_FIST_MIN_DIST = config.hand.pinch_fist_min_dist

# Identity matching
_MATCH_DIST = 120
_STATE_TIMEOUT = 0.5


# Hand calibration
HAND_CALIB = {"reference_scale_px": 0.0}


def _live_hand():
    """Return the live hand config (single read point for detectors)."""
    return config.hand


def sync_hand_params() -> None:
    """Re-read hand thresholds from config into the module constants.

    Kept for backward compatibility. New code reads config.hand.* live.
    """
    global _PINCH_ON, _PINCH_OFF, _FIST_TIP_MID, _FIST_FOLD_SCALE
    global _FIST_MIN_FOLDED, _DEB_ON, _DEB_OFF, _WRIST_SEP, _PINCH_FIST_MIN_DIST
    _PINCH_ON = config.hand.pinch_ratio_on
    _PINCH_OFF = config.hand.pinch_ratio_off
    _FIST_TIP_MID = config.hand.fist_tip_mid_ratio
    _FIST_FOLD_SCALE = config.hand.fist_fold_scale
    _FIST_MIN_FOLDED = config.hand.fist_min_folded
    _DEB_ON = config.hand.debounce_on
    _DEB_OFF = config.hand.debounce_off
    _WRIST_SEP = config.hand.min_wrist_separation
    _PINCH_FIST_MIN_DIST = config.hand.pinch_fist_min_dist


class HandState:
    """Per-hand tracking state with landmark smoother."""

    def __init__(self, id: int, smoother: LandmarkSmoother):
        self.id = id
        self.smoother = smoother
        self._last_wrist: tuple[float, float] | None = None
        self._gesture_state = {"pinch": 0, "fist": 0}
        self._last_seen = time.monotonic()


def _hand_scale(pts: list[tuple[float, float]]) -> float:
    """Compute hand scale (wrist to middle MCP distance)."""
    if not pts or len(pts) < 10:
        return 1.0
    dx = pts[9][0] - pts[0][0]
    dy = pts[9][1] - pts[0][1]
    s = math.hypot(dx, dy)
    return max(s, 1.0)


def _fist_fold(pts: list[tuple[float, float]]) -> int:
    """Count folded fingers (tip closer to palm than PIP)."""
    if len(pts) < 21:
        return 0
    folded = 0
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        d_tip = math.hypot(pts[tip][0] - pts[0][0], pts[tip][1] - pts[0][1])
        d_pip = math.hypot(pts[pip][0] - pts[0][0], pts[pip][1] - pts[0][1])
        if d_tip < d_pip:
            folded += 1
    return folded


def _pinch_dist(pts: list[tuple[float, float]]) -> float:
    """Distance between thumb and index tips."""
    if len(pts) < 21:
        return 0.0
    return math.hypot(pts[4][0] - pts[8][0], pts[4][1] - pts[8][1])


def _pinch_ratio(pts: list[tuple[float, float]]) -> float:
    """Pinch distance normalized by hand scale."""
    s = _hand_scale(pts)
    return _pinch_dist(pts) / s if s > 0 else 0.0


def _is_fist(pts: list[tuple[float, float]]) -> bool:
    hc = _live_hand()
    if len(pts) < 21:
        return False
    tip_mid = pts[12]
    mid_mcp = pts[9]
    wrist = pts[0]
    dist_tip_mid = math.hypot(tip_mid[0] - mid_mcp[0], tip_mid[1] - mid_mcp[1])
    dist_wrist_mid = math.hypot(mid_mcp[0] - wrist[0], mid_mcp[1] - wrist[1])
    if dist_wrist_mid == 0:
        return False
    ratio = dist_tip_mid / dist_wrist_mid
    folded = sum(1 for i in [8, 12, 16, 20]
                 if math.hypot(pts[i][0] - pts[i-3][0], pts[i][1] - pts[i-3][1])
                    < hc.fist_fold_scale * dist_wrist_mid)
    return ratio < hc.fist_tip_mid_ratio and folded >= hc.fist_min_folded


def _is_pinch(pts: list[tuple[float, float]]) -> bool:
    hc = _live_hand()
    if len(pts) < 21:
        return False
    return _pinch_ratio(pts) < hc.pinch_ratio_on


def _debounce(key: str, state: bool, st: HandState) -> bool:
    hc = _live_hand()
    counter = st._gesture_state.get(key, 0)
    threshold = hc.debounce_on if state else hc.debounce_off
    if state:
        counter += 1
        if counter >= threshold:
            st._gesture_state[key] = counter
            return True
    else:
        counter = 0
    st._gesture_state[key] = counter
    return False


def _match_hands(raw_landmarks: list, w: int, h: int) -> list[HandState]:
    """Match detected hands to existing tracked hands by wrist proximity."""
    global _states
    cur_wrist = [(lm[0].x * w, lm[0].y * h) for lm in raw_landmarks]
    prev = [(sid, st._last_wrist) for sid, st in _states.items()]

    matched = []
    used = set()
    for cw in cur_wrist:
        best_j, best_d = None, float(_MATCH_DIST)
        for j, (sid, pw) in enumerate(prev):
            if j in used or pw is None:
                continue
            d = math.hypot(cw[0] - pw[0], cw[1] - pw[1])
            if d < best_d:
                best_d, best_j = d, j
        if best_j is not None:
            used.add(best_j)
            matched.append(_states[prev[best_j][0]])
        else:
            st = HandState(id=_next_id(), smoother=LandmarkSmoother())
            _states[st.id] = st
            matched.append(st)

    for state, raw_lm in zip(matched, raw_landmarks):
        state._last_wrist = (raw_lm[0].x * w, raw_lm[0].y * h)
    return matched


def hand_detect(frame: np.ndarray, landmarker, smoother: LandmarkSmoother):
    """Run hand detection and return annotated frame + hand data."""
    h, w = frame.shape[:2]
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
    timestamp = int(time.monotonic() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp)

    if not result.hand_landmarks:
        return frame, []

    hand_data = []
    raw_landmarks = result.hand_landmarks
    raw_world_landmarks = result.hand_world_landmarks

    matched_states = _match_hands(raw_landmarks, w, h)

    for state, lm, wlm in zip(matched_states, raw_landmarks, raw_world_landmarks):
        pts = [(p.x * w, p.y * h) for p in lm]
        t = time.monotonic()
        pts = state.smoother.smooth(pts, t)

        gestures = {}
        gestures["fist"] = _debounce("fist", _is_fist(pts), state)
        gestures["pinch"] = _debounce("pinch", _is_pinch(pts), state)

        # Store for external consumers
        hand_info = {
            "id": state.id,
            "points": pts,
            "gestures": gestures,
            "world_landmarks": [(p.x, p.y, p.z) for p in wlm],
        }
        hand_data.append(hand_info)

        # Draw skeleton on frame
        _draw_hand_skeleton(frame, pts, gestures)

    # Update tracked states
    with _states_lock:
        for st in matched_states:
            _states[st.id] = st

    return frame, hand_data


def _draw_hand_skeleton(img: np.ndarray, pts: list[tuple[float, float]], gestures: dict):
    """Draw hand skeleton with TD-style emission."""
    from src.render.td_render import draw_line_em, draw_node_em, add_emission
    from src.ui import tokens as T

    # Connections
    connections = [
        (0, 1), (1, 2), (2, 3), (3, 4),
        (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12),
        (9, 13), (13, 14), (14, 15), (15, 16),
        (13, 17), (17, 18), (18, 19), (19, 20),
        (0, 17),
    ]

    emission = np.zeros((img.shape[0], img.shape[1], 3), dtype=np.float32)
    for a, b in connections:
        if a < len(pts) and b < len(pts):
            draw_line_em(emission, (int(pts[a][0]), int(pts[a][1])),
                         (int(pts[b][0]), int(pts[b][1])),
                         T.TD_CYAN if gestures.get("pinch") else T.TD_WHITE, 1)

    for i, pt in enumerate(pts):
        color = T.TD_CYAN if (i in [4, 8] and gestures.get("pinch")) else T.TD_WHITE
        draw_node_em(emission, (int(pt[0]), int(pt[1])), 2, color=color)

    add_emission(img, emission, T.CAM_DIM, T.BLOOM_STRENGTH, T.BLOOM_KERNEL, T.BLOOM_SIGMA)


def release() -> None:
    """Release MediaPipe resources (no-op if never created)."""
    global _landmarker
    if _landmarker is not None:
        with _landmarker_lock:
            if _landmarker is not None:
                _landmarker.close()
                _landmarker = None


def pick_detect_resolution(source: int, base_wh: tuple, hi_wh: tuple, budget_ms: int):
    """Benchmark and pick detection resolution (lo vs hi)."""
    import time
    from src.core.camera import open_camera

    def benchmark(w, h, n=10):
        cap = open_camera(source, w, h, 30, attempts=2, settle_s=0.2, prime_s=0.1)
        if cap is None:
            return float('inf')
        times = []
        for _ in range(n):
            t0 = time.monotonic()
            cap.read()
            times.append(time.monotonic() - t0)
        cap.release()
        return np.median(times) * 1000 if times else float('inf')

    base_ms = benchmark(*base_wh)
    if base_ms <= budget_ms:
        return base_wh[0], base_wh[1], base_ms, "base"
    hi_ms = benchmark(*hi_wh)
    if hi_ms <= budget_ms:
        return hi_wh[0], hi_wh[1], hi_ms, "hi"
    # Neither fits budget; return the faster one
    if base_ms <= hi_ms:
        return base_wh[0], base_wh[1], base_ms, "base (budget exceeded)"
    return hi_wh[0], hi_wh[1], hi_ms, "hi (budget exceeded)"


def calibrate_hand(pts: list[tuple[float, float]]) -> dict:
    """Compute calibration values from an open hand."""
    scale = _hand_scale(pts)
    pinch = _pinch_ratio(pts)
    folded = _fist_fold(pts)
    pinch_fist_dist = 0.0
    if folded >= 3:
        pinch_fist_dist = _pinch_dist(pts) / scale if scale > 0 else 1.0
    return {
        "reference_scale_px": scale,
        "pinch_ratio_on": min(pinch * 0.8, 0.25),
        "pinch_ratio_off": min(pinch * 1.2, 0.35),
        "pinch_fist_min_dist": max(pinch_fist_dist * 1.3, 0.8),
    }


# Import at end to avoid circular issues
import threading
import time