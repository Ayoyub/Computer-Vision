# 3D Wheel Carousel Menu — Class-Level Skill

## Trigger
Use when `menu_phase == 1` and the user controls a 3D wheel carousel via wrist X-position.

## Always-On Rules
1. **Wrist X drives rotation** — The carousel rotates continuously based on horizontal wrist position (`wrist_x - DISPLAY_W/2`). No accumulation: each frame adds/subtracts a fixed delta, so holding fists still does not close/reopen the menu.
2. **Front item auto-selected** — The item whose angle is closest to 270° (bottom center) is always the hovered index. No cursor-angle matching needed.
3. **Pinch to confirm** — When `pincement` becomes true, the front item is selected and `menu_phase` transitions to `0` (idle).
4. **Double-fist to close** — When both fists are held in `close_requested` state for `GESTURE['double_fist_frames']`, the menu closes and returns to `menu_phase == 0`.
5. **Released fists reopen** — If both fists were held and then released, the menu returns to `open` state (user changed mind).

## Menu Rotation Formula
```
rot_delta = (wrist_x - DISPLAY_W/2) / (DISPLAY_W/2) * carousel_sensitivity
menu_rotation = (menu_rotation + rot_delta) % 360
```
- `carousel_sensitivity` from `config['MENU']['carousel_sensitivity']` defaults to `1.2`.
- Faster wrist movement → larger rotation step.
- Stationary hand → no rotation (delta ≈ 0).

## Supported Menus
- **Main menu**: 4 options (Shapes, Mouse, Glob, Quit).
- **Shapes spawn menu**: 4 options (Sphere, Pyramid, Cancel [close], Quit).

## Supporting Files
- `skills/references/wheel-carousel-geometry.md` — geometric constants and formulas.
- `skills/templates/wheel-carousel.html` — HTML preview of the carousel (optional, for documentation).

## Pitfalls
- **Avoid accumulation**: Do NOT add a fixed rotation when the hand is stationary; the delta should be zero when `wrist_x` is centered.
- **Do not use cursor-angle matching** — the front item is always determined by angle proximity to 270°, not by where the cursor sits.
- **Double-fist state machine** must be a 3-state machine (`idle → open → close_requested`), not a simple on/off toggle.

## References
- `skills/references/wheel-carousel-geometry.md` — geometric constants and the rotation formula.
- `skills/templates/wheel-carousel.html` — HTML preview (optional).

## Commands
```bash
# To invoke from main.py (already wired):
# The carousel runs each frame while menu_phase == 1.
# No extra command needed — it's driven by wrist X-position.
```
