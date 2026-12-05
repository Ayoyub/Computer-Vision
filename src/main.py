"""
Computer-Vision — Hand-controlled AR with 3D carousel menu
═══════════════════════════════════════════════════════════
New modular entry point using src/ package architecture.
"""
import os
import sys

# Make the repo root importable regardless of how this file is launched
# (python src/main.py, uv run python -m src.main, or the root shim).
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import time

import cv2

from src.core import config, AppState
from src.core.state import app_state
from src.core.threads import CameraStream, DetectionThread
from src.input.hand_detect import hand_detect, release, sync_hand_params
from src.input.gestures import check_double_fist, read_two_hand_spread, draw_double_fist_hint
from src.render import td
from src.render.shapes import MatrixSphere3D, MatrixPyramid3D
from src.ui.menu import (draw_carousel, draw_hud, draw_hint,
                         sync_menu_params)
from src.modes import MenuMode, ShapesMode, MouseMode, GlobMode
from src.utils.kalman import LandmarkSmoother
from src import startup


def main() -> int:
    """Main entry point."""
    # Pre-flight checks
    import setup_check
    if not setup_check.check():
        return 1

    # Settings GUI
    if "--settings" in sys.argv:
        from src.ui.settings_gui import open_settings
        open_settings()
        return 0

    # Auto detection resolution
    if config.camera.detect_auto:
        base_wh = (config.camera.detect_w, config.camera.detect_h)
        hi_wh = (config.camera.detect_hi_w, config.camera.detect_hi_h)
        budget = config.camera.detect_latency_budget_ms
        from src.input.hand_detect import pick_detect_resolution
        detect_w, detect_h, _ms, label = pick_detect_resolution(
            config.camera.source, base_wh, hi_wh, budget)
        print(f"Detection resolution: {detect_w}x{detect_h} ({label})")
    else:
        detect_w, detect_h = config.camera.detect_w, config.camera.detect_h
        print(f"Detection resolution: {detect_w}x{detect_h} (fixed)")

    # Initialize state — hand_data points are in DETECT coords and every
    # consumer maps them to display via sx/sy, so scale MUST derive from
    # the same detect/display sizes used for the resize below.
    app_state.detect_w = detect_w
    app_state.detect_h = detect_h
    app_state.display_w = config.camera.display_w
    app_state.display_h = config.camera.display_h
    app_state.update_scale()

    # Startup calibration
    if not startup.run_startup():
        return 0

    # Startup calibration mutates config.hand live; refresh the back-compat
    # snapshot names so external importers see the same values the live
    # detectors read. (menu/td syncs are also safe before first draw.)
    sync_hand_params()
    sync_menu_params()
    td.sync_td_params()

    # Camera & detection
    cam = CameraStream(config.camera.source, config.camera.display_w, config.camera.display_h)
    det = DetectionThread()

    # Initialize modes
    menu_mode = MenuMode(app_state)
    shapes_mode = ShapesMode(app_state)
    mouse_mode = MouseMode(app_state)
    glob_mode = GlobMode(app_state)

    # Store cam/det references on app_state for mode switching
    app_state.cam = cam
    app_state.det = det

    print("Ready — fist + 2 pinches opens menu | fist-grab rotates | pull ball selects | both fists = back")

    try:
        while True:
            frame = cam.read()
            if frame is None:
                # No frame yet (camera warming / dead): don't busy-spin.
                time.sleep(0.01)
                continue

            # Submit to detection thread
            det.submit(cv2.resize(frame, (app_state.detect_w, app_state.detect_h)))
            # Freshness matters: a pose older than ~1s must not drive
            # gestures (mode transitions / dead camera would otherwise
            # replay a ghost pose). The display frame is still held.
            res_frame, hand_data, _age, _seq = det.get_fresh()

            display = cv2.resize(res_frame, (app_state.display_w, app_state.display_h)) \
                      if res_frame is not None else frame

            # Update current mode
            if app_state.mode == 'menu':
                menu_mode.update(frame, hand_data, display)
            elif app_state.mode == 'shapes':
                shapes_mode.update(frame, hand_data, display)
            elif app_state.mode == 'mouse':
                mouse_mode.update(frame, hand_data, display)
            elif app_state.mode == 'glob':
                glob_mode.update(frame, hand_data, display)

            # Action dispatch (from menu selection)
            if app_state.action is not None:
                action = app_state.action
                app_state.action = None
                if action == "Quit":
                    break
                elif action == "Mouse":
                    app_state.mode = 'mouse'
                    mouse_mode.enter()
                elif action == "Glob":
                    app_state.mode = 'glob'
                    glob_mode.enter()
                elif action == "Shapes":
                    app_state.mode = 'shapes'
                    shapes_mode.enter()

            cv2.imshow("Vision AI", display)
            if cv2.waitKey(1) == 27:  # ESC: close menu first, quit when closed
                if app_state.mode == 'menu' and app_state.menu.phase == 1:
                    menu_mode.enter()
                    app_state.trigger_nav_guard()
                else:
                    break

    finally:
        print("Cleaning up...")
        det.stop()
        cam.stop()
        release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    import cv2
    sys.exit(main())