---
name: inverse-project-cutouts
description: Perform inverse central optical projection from a 2D bridged stencil into 3D ray-aligned truncated frustums, subtract via manifold3d, and assemble LED-compatible shade and base geometry with build123d.
---

# Inverse Project Cutouts Runbook

Use this skill when turning `mask_bridged.png` into watertight 3D shade and base meshes aligned to a point/compact LED emitter.

## 1. Coordinate Convention
- **Emitter center**: `L = (0, 0, Z_led)` in millimeters, determined by the selected `led_preset` (`source/presets/led_presets.yaml`).
- **Projection wall plane**: Located at `Y = +D_wall` (`wall_distance_mm`), facing `+Y`:
  - Horizontal wall axis: `u = +X` (meters/mm right on the wall)
  - Vertical wall axis: `v = -Z` (downward on the wall, aligning image top-to-bottom with `+Z` to `-Z`)
  - Wall normal: `n = u × v = +Y` (right-handed).
- **Bed seating**: All parts sit on the build plate at `Z >= 0`.

## 2. Truncated Ray Frustum Construction
Never use naive surface-normal extrusion for cutouts. Instead:
1. Vectorize `mask_bridged.png` contours (with holes preserved) into `(u, v)` polygons in wall-plane coordinates scaled to `projection_width_mm`.
2. Map each polygon vertex `(u, v)` onto a point `P_wall = (u, +D_wall, Z_led - v)` on the target wall, forming ray direction `r = normalize(P_wall - L)`.
3. Construct a **truncated 3D ray frustum** along `r` for each polygon ring:
   - `V_near = L + t_near * r`, positioned strictly inside the inner wall surface of the shade (`r_inner - margin`).
   - `V_far = L + t_far * r`, positioned strictly outside the outer wall surface (`r_outer + margin`).
   - Triangulate the near cap, far cap, and side quads with consistent outward winding (`is_winding_consistent == True`) so `manifold3d` receives closed, watertight frustum cutters.
4. For `cylinder` lamps with `repeat_count > 1`, replicate the frustum cutters evenly around the `Z` axis (`360° / repeat_count`).

## 3. `manifold3d` Batch Subtraction
- Convert the raw `build123d` shade shell (`wall_thickness_mm >= 1.2`, default `1.6 mm`) and all frustum cutters into `manifold3d.Manifold` solids.
- Perform a single **batch union** of all frustum cutters, then a single **boolean difference** (`shade_shell - cutter_union`).
- Doing batch boolean subtraction in `manifold3d` avoids sequential tolerance drift and guarantees exact 2-manifold output (`is_watertight == True`, `volume > 0`).
- Verify `connected_components == 1` (`len(mesh.split(only_watertight=False)) == 1`); a cutout must never sever the top ring from the bottom skirt.

## 4. `build123d` LED Base & Assembly Modes
Select pocket dimensions (`pocket_diameter_mm`, `pocket_depth_mm`, `emitter_offset_from_bottom_mm`) from `source/presets/led_presets.yaml` and maintain `>= 10.0 mm` radial/vertical thermal clearance from the emitter to the shade wall.
- **`split-parts`** (recommended):
  - Generate `shade.stl` and `base.stl` as two separate printable parts.
  - Apply **`0.25 mm` slip-fit radial clearance** on the mating lip/step between base and shade so matte black PLA prints snap together smoothly without sanding.
  - Package both parts into `lamp_assembly.3mf`.
- **`single-body`**:
  - Eliminate the slip-fit gap (`0.0 mm` clearance with slight positive overlap) and boolean-union the shade and base into a single `lamp_single_body.stl`.
  - Confirm `connected_components == 1` after union.
