"""main.py — Vision AI : radial menu, shapes 3D, modes (mouse / glob)

Thin shim that delegates to the modular entry point in src/main.py.
The monolithic implementation that lived here before the src/ refactor
(commit 66e9d5a) is gone; the flat modules it imported (config, gestures,
hand_detect, shapes_3d, td_render) were moved into src/ and deleted from
the root, so this file can no longer run standalone.
"""
import sys

from src.main import main

if __name__ == "__main__":
    import setup_check
    if not setup_check.check():
        sys.exit(1)
    sys.exit(main())