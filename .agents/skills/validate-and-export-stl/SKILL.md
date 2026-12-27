---
name: validate-and-export-stl
description: Validate geometric manifold invariants, run forward ray-cast Shadow IoU simulation (gate >= 0.92), inspect renders via Print3D and OpenSCAD MCPs, and promote verified lamp runs from outputs/<run_id>/ to production/<name>/.
---

# Validate and Export STL Runbook

Use this skill after 3D mesh generation to verify all geometric, optical, and DFM gates before promoting a run to `production/`.

## 1. Python Mesh Validation (`validate_mesh`)
Run `validate_mesh` on every generated STL (`shade.stl`, `base.stl`, or `lamp_single_body.stl`) and verify `report.json` reports:
- `is_watertight == True`
- `is_winding_consistent == True`
- `volume > 0`
- Zero degenerate (zero-area) triangles and finite bounding box
- `min_z == 0.0` (`Z >= 0`, seated flat on the print bed)
- `connected_components == 1` (`len(mesh.split(only_watertight=False)) == 1`)

## 2. Forward Shadow IoU Simulation
- Cast rays from `L = (0, 0, Z_led)` through the triangulated `shade.stl` mesh onto the projection wall at `Y = +D_wall`.
- Render `outputs/<run_id>/shadow_preview.png` and compute:
  - **`stencil_iou`**: IoU between the simulated wall shadow/light pattern and `mask_bridged.png`. **Release gate: `stencil_iou >= 0.92`**.
  - **`target_iou`**: IoU between the simulated wall projection and the unbridged original silhouette (`mask_raw.png`), quantifying visual fidelity loss due to structural bridges.
  - **`penumbra_mm`**: Geometric blur width `d_LED * (D_wall - r_wall) / r_wall` reported for the chosen `led_preset`.
- If `stencil_iou < 0.92`, check for ray clipping by the base/top rim, inverted winding, or insufficiently deep `V_near` / `V_far` frustum bounds.

## 3. MCP Visual & Printability Verification
Before promoting to `production/`:
1. **Print3D MCP (`print3d`)**:
   - Run `mesh_inspect` and `printability_check` on each STL in `outputs/<run_id>/`.
   - Confirm wall thickness `>= 1.2 mm` (default `1.6 mm`), zero non-manifold edges, and clean OrcaSlicer dry-run (`0.2 mm` layer height, `0.4 mm` nozzle, 4 perimeters, no supports).
2. **OpenSCAD MCP (`openscad`)**:
   - Render orthogonal and isometric views (`import("shade.stl");`) plus a vertical cross-section (`intersection()`) at `X = 0` or `Y = 0` to visually confirm frustum taper, base-to-shade `0.25 mm` clearance (in `split-parts`), and absence of thin hanging slivers.

## 4. Export & Promotion to `production/`
- Never write generated meshes directly into `production/`.
- Keep intermediate artifacts in `outputs/<run_id>/`:
  - `mask_raw.png`, `mask_bridged.png`, `shadow_preview.png`, `unfolded_stencil.svg`, `shade.stl`, `base.stl` (or `lamp_single_body.stl`), `lamp_assembly.3mf`, `report.json`.
- Once all gates pass, promote the run cleanly:
  ```bash
  ai-shadow-lamp promote <run_id> --name <lamp_name>
  # or via API: POST /api/runs/<run_id>/promote?name=<lamp_name>
  ```
- Verify `production/<lamp_name>/` contains the final meshes and `report.json`.
