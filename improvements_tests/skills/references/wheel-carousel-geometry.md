# Wheel Carousel Geometry

## Elliptical Projection
Items are projected on an ellipse in X-Z space:
- Horizontal radius: `RADIUS_X = MENU_RADIUS * 1.2`
- Vertical (depth) radius: `RADIUS_Z = MENU_RADIUS * 0.8`
- Screen position:
  ```
  x = cx + cos(angle) * RADIUS_X
  y = cy + sin(angle) * RADIUS_Z * 0.4
  ```
  The `0.4` factor creates a slight tilt for better depth perception.

## Depth-Based Scaling
- Depth range: `z ∈ [-1.0, +1.0]` (back to front)
- Normalized depth: `depth_t = (z + 1) / 2.0` → `[0.0, 1.0]`
- Scale range: `scale = ITEM_MIN_SCALE + depth_t * (1.0 - ITEM_MIN_SCALE)`
  - Back item (`z = -1`): `scale = ITEM_MIN_SCALE` (default `0.5`)
  - Front item (`z = +1`): `scale = 1.0`

## Rotation Formula
- Wrist X to rotation delta:
  ```
  rot_delta = (wrist_x - DISPLAY_W/2) / (DISPLAY_W/2) * carousel_sensitivity
  ```
  - Maps `[0, DISPLAY_W]` to `[-carousel_sensitivity, +carousel_sensitivity]`
  - Stationary hand at center: `rot_delta = 0`
- Carousel angle update:
  ```
  menu_rotation = (menu_rotation + rot_delta) % 360
  ```

## Item Angle Calculation
For item `i` with base angle `base_angle_i`:
```
angle_deg = (base_angle_i + menu_rotation) % 360
```

## Hovered Item
The hovered item is the one whose `angle_deg` is closest to 270°:
```
hovered_idx = argmin_i min(|angle_deg_i - 270|, 360 - |angle_deg_i - 270|)
```

## Commands
No direct commands — the carousel runs each frame while `menu_phase == 1`.
