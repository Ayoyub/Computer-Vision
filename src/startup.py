"""Startup calibration screen with threaded detection.

Calibration sequence (four prompted gestures):
  1. Open hand      — reference hand scale
  2. Closed fist    — fist fold reference
  3. Pinch          — open-hand thumb/index ratio
  4. Pinch + fist   — pinching fingers extended while the other fingers
                       stay folded → sets pinch_fist_min_dist so a plain
                       fist never registers as a pinch.
"""
import cv2
import math
import time
import threading
import numpy as np

import mediapipe as mp

from src.core.camera import open_camera
from src.core.config import config
from src.utils.kalman import LandmarkSmoother
import src.input.hand_detect as hand_detect_mod
from src.input.hand_detect import get_landmarker
import src.render.td_render as td
from src.ui import tokens as T


# Raw key codes — cv2.waitKey returns different values depending on the
# Qt backend (X11 keysyms vs Qt keys), so accept both for each arrow.
_K_UP    = {0xFF52, 0x010000EA}   # X11 Up, Qt Up
_K_DOWN  = {0xFF54, 0x010000EC}
_K_LEFT  = {0xFF51, 0x010000E9}
_K_RIGHT = {0xFF53, 0x010000EB}

# Detection runs on a small frame for speed; display stays full res
_DET_W, _DET_H = 640, 360

_CALIB_STEPS = 4
_CALIB_SAMPLES = 25


class _StartupState:
    def __init__(self):
        self.fist_min_folded = config.hand.fist_min_folded
        self.pinch_ratio_on  = config.hand.pinch_ratio_on
        self.pinch_ratio_off = config.hand.pinch_ratio_off
        self.pinch_fist_min_dist = config.hand.pinch_fist_min_dist
        self.pinch_active: bool = False
        self.calibrated: bool = False
        self.plain_fist_tip_mean: float = 0.0  # from the plain-fist step
        self.hand_scale: float | None = None
        self.benchmark_ms: float | None = None
        self.benchmark_res: str | None = None
        self.prev_key: int | None = None
        self.calib_progress: list = []   # per-step sample counts (for checklist)
        self.calib_ok: list = []         # per-step success


class _StartupDetectionThread:
    def __init__(self, landmarker, det_w=_DET_W, det_h=_DET_H):
        self.landmarker = landmarker
        self.frame = None
        self.result = None
        self._lock = threading.Lock()
        self._running = True
        self._det_w, self._det_h = det_w, det_h
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        smoother = LandmarkSmoother()
        while self._running:
            with self._lock:
                frame = self.frame
            if frame is None:
                time.sleep(0.005)
                continue
            res_frame, hand_data = hand_detect_mod.hand_detect(frame, self.landmarker, smoother)
            with self._lock:
                self.result = (res_frame, hand_data)

    def submit(self, frame):
        with self._lock:
            self.frame = frame

    def get(self):
        with self._lock:
            return self.result

    def stop(self):
        self._running = False
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


# Landmark measurement helpers (pts in arbitrary pixel space)

def _hand_scale(pts):
    if not pts or len(pts) < 10:
        return 1.0
    return max(math.hypot(pts[9][0] - pts[0][0], pts[9][1] - pts[0][1]), 1.0)


def _fist_fold(pts):
    if len(pts) < 21:
        return 0
    folded = 0
    for tip, pip in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        d_tip = math.hypot(pts[tip][0] - pts[0][0], pts[tip][1] - pts[0][1])
        d_pip = math.hypot(pts[pip][0] - pts[0][0], pts[pip][1] - pts[0][1])
        if d_tip < d_pip:
            folded += 1
    return folded


def _pinch_dist(pts):
    if len(pts) < 9:
        return 0.0
    return math.hypot(pts[4][0] - pts[8][0], pts[4][1] - pts[8][1])


def _pinch_ratio(pts):
    s = _hand_scale(pts)
    return _pinch_dist(pts) / s if s > 0 else 0.0


def _is_pinch(pts):
    hc = config.hand
    return _pinch_ratio(pts) < hc.pinch_ratio_on


def _is_fist(pts):
    hc = config.hand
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


def _draw_hand_skeleton(img, pts, gestes):
    from src.render.td_render import draw_line_em, draw_node_em, add_emission
    from src.render.td_render import TD_CYAN, TD_WHITE, CAM_DIM, BLOOM_STRENGTH, BLOOM_KERNEL, BLOOM_SIGMA
    from src.ui import tokens as T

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
                         TD_CYAN if gestes.get("pinch") else TD_WHITE, 1)
    for i, pt in enumerate(pts):
        color = TD_CYAN if (i in [4, 8] and gestes.get("pinch")) else TD_WHITE
        draw_node_em(emission, (int(pt[0]), int(pt[1])), 2, core=color)
    add_emission(img, emission, CAM_DIM, BLOOM_STRENGTH, BLOOM_KERNEL, BLOOM_SIGMA)


def _draw_pictogram(img, step: int, cx: int, cy: int, scale: float = 1.0):
    """Draw calibration step pictogram (top-right)."""
    s = int(80 * scale)
    x = cx - s
    y = cy - s
    if step == 0:
        # Open hand
        cv2.circle(img, (x + s//2, y + s//2), s//3, T.S["accent"], 3)
        for dx in [-s//3, 0, s//3]:
            cv2.line(img, (x + s//2, y + s//2), (x + s//2 + dx, y + s//2 - s//3), T.S["accent"], 3)
    elif step == 1:
        # Fist
        cv2.circle(img, (x + s//2, y + s//2), s//3, T.S["accent"], -1)
    elif step == 2:
        # Pinch
        cv2.circle(img, (x + s//2 - s//4, y + s//2), s//6, T.S["accent"], -1)
        cv2.circle(img, (x + s//2 + s//4, y + s//2), s//6, T.S["accent"], -1)
        cv2.line(img, (x + s//2 - s//4, y + s//2), (x + s//2 + s//4, y + s//2), T.S["accent"], 3)
    elif step == 3:
        # Pinch + fist
        cv2.circle(img, (x + s//2, y + s//2), s//3, T.S["accent"], -1)
        cv2.circle(img, (x + s//2 - s//4, y + s//2 - s//4), s//6, T.S["accent"], -1)
        cv2.circle(img, (x + s//2 + s//4, y + s//2 - s//4), s//6, T.S["accent"], -1)
        cv2.line(img, (x + s//2 - s//4, y + s//2 - s//4), (x + s//2 + s//4, y + s//2 - s//4), T.S["accent"], 3)


def _run_calibration(state, cap) -> bool:
    """Run the 4-step calibration. Returns True on success."""
    prompts = [
        "open hand — hold flat, fingers spread",
        "closed fist — make a tight fist",
        "pinch — thumb & index tip together",
        "pinch + fist — pinch while keeping other fingers folded",
    ]

    for step in range(_CALIB_STEPS):
        state.calib_progress.append(0)
        state.calib_ok.append(False)

        # Countdown
        for c in range(3, 0, -1):
            for _ in range(20):  # ~300ms per frame at 60fps
                ok, frame = cap.read()
                if not ok:
                    return False
                frame = cv2.flip(frame, 1)
                display = cv2.resize(frame, (config.camera.display_w, config.camera.display_h))
                h, w = display.shape[:2]
                cv2.putText(display, f"STEP {step+1}/{_CALIB_STEPS}: {prompts[step]}",
                            (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, T.S["text"], 2, cv2.LINE_AA)
                cv2.putText(display, f"GET READY: {c}",
                            (40, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.2, T.S["accent"], 3, cv2.LINE_AA)
                _draw_pictogram(display, step, w - 40, 40)
                cv2.imshow("Vision AI — Calibration", display)
                if cv2.waitKey(1) == 27:
                    return False
                time.sleep(0.016)

        # Sampling
        samples_needed = _CALIB_SAMPLES
        collected = []
        start_time = time.monotonic()
        timeout = config.startup.prompt_timeout_s

        while len(collected) < samples_needed:
            ok, frame = cap.read()
            if not ok:
                return False
            frame = cv2.flip(frame, 1)
            display = cv2.resize(frame, (config.camera.display_w, config.camera.display_h))
            h, w = display.shape[:2]

            # Timeout check
            if timeout > 0 and time.monotonic() - start_time > timeout:
                print(f"Calibration step {step+1} timed out")
                return False

            # Detect
            small = cv2.resize(frame, (_DET_W, _DET_H))
            res_frame, hand_data = hand_detect_mod.hand_detect(small, get_landmarker(), LandmarkSmoother())
            if res_frame is not None:
                # Scale hand data back to display coordinates
                sx = w / _DET_W
                sy = h / _DET_H
                for hd in hand_data:
                    hd['points'] = [(p[0] * sx, p[1] * sy) for p in hd['points']]
                # Draw skeleton on display
                for hd in hand_data:
                    _draw_hand_skeleton(display, hd['points'], hd['gestures'])

            # Check gesture
            valid = False
            if hand_data:
                hd = hand_data[0]
                if step == 0:  # Open hand
                    if not _is_fist(hd['points']) and not _is_pinch(hd['points']):
                        scale = _hand_scale(hd['points'])
                        if scale > 50:
                            valid = True
                elif step == 1:  # Fist
                    if _is_fist(hd['points']):
                        valid = True
                elif step == 2:  # Pinch
                    if _is_pinch(hd['points']) and not _is_fist(hd['points']):
                        valid = True
                elif step == 3:  # Pinch + fist
                    if _is_pinch(hd['points']) and _is_fist(hd['points']):
                        valid = True

            if valid:
                collected.append(hd['points'])
                state.calib_progress[step] += 1

            # Draw progress
            pct = len(collected) / samples_needed
            bar_w = 300
            bar_x = (w - bar_w) // 2
            bar_y = h // 2 + 50
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20), T.S["border"], 2)
            cv2.rectangle(display, (bar_x, bar_y), (bar_x + int(bar_w * pct), bar_y + 20), T.S["ok"], -1)
            cv2.putText(display, f"{len(collected)}/{samples_needed}",
                        (w // 2 - 40, bar_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, T.S["text"], 1, cv2.LINE_AA)

            cv2.putText(display, f"STEP {step+1}/{_CALIB_STEPS}: {prompts[step]}",
                        (40, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, T.S["text"], 2, cv2.LINE_AA)
            _draw_pictogram(display, step, w - 40, 40)

            cv2.imshow("Vision AI — Calibration", display)
            if cv2.waitKey(1) == 27:
                return False

        # Compute calibration values from collected samples
        if step == 0:
            scales = [_hand_scale(p) for p in collected]
            state.hand_scale = sum(scales) / len(scales)
            print(f"Calibrated hand scale: {state.hand_scale:.1f}px")
        elif step == 1:
            folds = [_fist_fold(p) for p in collected]
            state.fist_min_folded = max(2, int(sum(folds) / len(folds) - 1))
            config.hand.fist_min_folded = state.fist_min_folded
            print(f"Calibrated fist_min_folded: {state.fist_min_folded}")
        elif step == 2:
            ratios = [_pinch_ratio(p) for p in collected]
            mean_ratio = sum(ratios) / len(ratios)
            state.pinch_ratio_on = max(0.15, mean_ratio * 0.8)
            state.pinch_ratio_off = min(0.5, mean_ratio * 1.3)
            config.hand.pinch_ratio_on = state.pinch_ratio_on
            config.hand.pinch_ratio_off = state.pinch_ratio_off
            print(f"Calibrated pinch: on={state.pinch_ratio_on:.2f}, off={state.pinch_ratio_off:.2f}")
        elif step == 3:
            dists = [_pinch_dist(p) / _hand_scale(p) for p in collected]
            state.pinch_fist_min_dist = max(0.6, sum(dists) / len(dists) * 1.2)
            config.hand.pinch_fist_min_dist = state.pinch_fist_min_dist
            print(f"Calibrated pinch+fist dist: {state.pinch_fist_min_dist:.2f}")

        state.calib_ok[step] = True

        # Pause between steps
        if step < _CALIB_STEPS - 1:
            pause = config.startup.pause_between_steps_s
            for _ in range(int(pause * 60)):
                ok, frame = cap.read()
                if not ok:
                    return False
                frame = cv2.flip(frame, 1)
                display = cv2.resize(frame, (config.camera.display_w, config.camera.display_h))
                h, w = display.shape[:2]
                cv2.putText(display, f"Step {step+1} OK — Next: {prompts[step+1]}",
                            (40, h // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, T.S["ok"], 2, cv2.LINE_AA)
                cv2.imshow("Vision AI — Calibration", display)
                if cv2.waitKey(1) == 27:
                    return False
                time.sleep(1/60)

    return True


def run_startup() -> bool:
    """Run startup calibration. Returns True if successful and should launch main app."""
    # Auto detection resolution
    if config.camera.detect_auto:
        base_wh = (config.camera.detect_w, config.camera.detect_h)
        hi_wh = (config.camera.detect_hi_w, config.camera.detect_hi_h)
        budget = config.camera.detect_latency_budget_ms
        from src.input.hand_detect import pick_detect_resolution
        detect_w, detect_h, bench_ms, label = pick_detect_resolution(
            config.camera.source, base_wh, hi_wh, budget)
        print(f"Detection resolution: {detect_w}x{detect_h} ({label})")
    else:
        detect_w, detect_h = config.camera.detect_w, config.camera.detect_h
        print(f"Detection resolution: {detect_w}x{detect_h} (fixed)")

    state = _StartupState()

    cap = open_camera(config.camera.source, config.camera.display_w,
                       config.camera.display_h, config.camera.camera_fps)
    if cap is None:
        print(f"ERROR: could not open camera {config.camera.source}. Use --settings to pick a different source.")
        return False

    det_thread = _StartupDetectionThread(get_landmarker())
    last_res = None

    print("Startup: hold your hand in front of the camera. Press SPACE to calibrate.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)

        if det_thread is not None:
            # Detect on the small frame — full-res detection caps the
            # screen at ~8 fps on a mid-range machine.
            small = cv2.resize(frame, (_DET_W, _DET_H))
            det_thread.submit(small)
            # Freshness matters here too: a pose older than ~1s must
            # read as "no hand" (landmarker stall would otherwise
            # freeze the feedback skeleton on a ghost pose).
            result = det_thread.get()
            if result:
                last_res = result

        display = cv2.resize(frame, (config.camera.display_w, config.camera.display_h))

        if last_res:
            res_frame, hand_data = last_res
            # Scale hand data back to display coordinates
            sx = config.camera.display_w / _DET_W
            sy = config.camera.display_h / _DET_H
            for hd in hand_data:
                hd['points'] = [(p[0] * sx, p[1] * sy) for p in hd['points']]
                _draw_hand_skeleton(display, hd['points'], hd['gestures'])

        # Draw UI
        h, w = display.shape[:2]
        cv2.putText(display, "Vision AI — Hand Calibration", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, T.S["text"], 2, cv2.LINE_AA)
        cv2.putText(display, "Press SPACE to start calibration", (40, 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, T.S["text_dim"], 1, cv2.LINE_AA)
        cv2.putText(display, "ESC to quit", (40, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, T.S["text_dim"], 1, cv2.LINE_AA)

        cv2.imshow("Vision AI — Calibration", display)

        key = cv2.waitKey(1)
        if key == 27:  # ESC
            cv2.destroyAllWindows()
            return False

        if key == 32 and state.prev_key != 32:  # SPACE
            state.prev_key = 32
            if not state.calibrated:
                # Free the camera: stop the detection thread (it holds a
                # reference to the old frame, and the calibration needs
                # exclusive access to the landmarker).
                if det_thread is not None:
                    det_thread.stop()
                det_thread = None
                cap.release()
                cap = open_camera(config.camera.source, config.camera.display_w,
                                   config.camera.display_h, config.camera.camera_fps)
                if cap is None:
                    print("Calibration: could not reopen camera — check device / --settings.")
                    state.calibrated = True
                    state.prev_key = None
                    # Reopen for the tuning loop; if this also fails, bail.
                    cap = open_camera(config.camera.source, config.camera.display_w,
                                       config.camera.display_h, config.camera.camera_fps)
                    if cap is None:
                        cv2.destroyAllWindows()
                        return False
                    det_thread = _StartupDetectionThread(get_landmarker())
                    continue
                state.calib_progress = [0] * _CALIB_STEPS
                state.calib_ok = [False] * _CALIB_STEPS
                _ok = _run_calibration(state, cap)
                cap.release()
                if not _ok:
                    cv2.destroyAllWindows()
                    return False
                cap = open_camera(config.camera.source, config.camera.display_w,
                                   config.camera.display_h, config.camera.camera_fps)
                if cap is None:
                    print("ERROR: camera lost after calibration. Check device / --settings.")
                    cv2.destroyAllWindows()
                    return False
                det_thread = _StartupDetectionThread(get_landmarker())
                state.calibrated = True
                print("Calibration complete! Use arrow keys to fine-tune, SPACE to re-calibrate.")
            else:
                # Re-calibrate
                state.calibrated = False
                state.calib_progress = []
                state.calib_ok = []
                print("Re-calibrating...")

        # Arrow keys (raw waitKey value — no 0xFF masking, which destroys
        # the arrow keysyms)
        elif key in _K_UP and state.prev_key not in _K_UP:
            state.prev_key = key
            if state.calibrated:
                if state.pinch_fist_min_dist < 1.60:
                    state.pinch_fist_min_dist = round(state.pinch_fist_min_dist + 0.05, 2)
                    print(f"pinch+fist dist → {state.pinch_fist_min_dist:.2f}")
            elif state.fist_min_folded < 4:
                state.fist_min_folded += 1
                print(f"fist_min_folded → {state.fist_min_folded}")
        elif key in _K_DOWN and state.prev_key not in _K_DOWN:
            state.prev_key = key
            if state.calibrated:
                if state.pinch_fist_min_dist > 0.60:
                    state.pinch_fist_min_dist = round(state.pinch_fist_min_dist - 0.05, 2)
                    print(f"pinch+fist dist → {state.pinch_fist_min_dist:.2f}")
            elif state.fist_min_folded > 2:
                state.fist_min_folded -= 1
                print(f"fist_min_folded → {state.fist_min_folded}")
        elif key in _K_LEFT and state.prev_key not in _K_LEFT:
            state.prev_key = key
            step = 0.01
            if state.pinch_ratio_on > 0.10:
                state.pinch_ratio_on = round(state.pinch_ratio_on - step, 2)
            if state.pinch_ratio_off > 0.25:
                state.pinch_ratio_off = round(state.pinch_ratio_off - step, 2)
            print(f"pinch on={state.pinch_ratio_on}, off={state.pinch_ratio_off}")
        elif key in _K_RIGHT and state.prev_key not in _K_RIGHT:
            state.prev_key = key
            step = 0.01
            if state.pinch_ratio_on < 0.45:
                state.pinch_ratio_on = round(state.pinch_ratio_on + step, 2)
            if state.pinch_ratio_off < 0.60:
                state.pinch_ratio_off = round(state.pinch_ratio_off + step, 2)
            print(f"pinch on={state.pinch_ratio_on}, off={state.pinch_ratio_off}")
        elif key != -1:
            state.prev_key = key

        if state.calibrated and state.prev_key is not None:
            # Apply live
            config.hand.fist_min_folded = state.fist_min_folded
            config.hand.pinch_ratio_on = state.pinch_ratio_on
            config.hand.pinch_ratio_off = state.pinch_ratio_off
            config.hand.pinch_fist_min_dist = state.pinch_fist_min_dist
            # Re-sync module-level constants so calibrated values take effect
            hand_detect_mod.sync_hand_params()

    if det_thread is not None:
        det_thread.stop()
    cv2.destroyAllWindows()
    print("Launching main app …")
    return True