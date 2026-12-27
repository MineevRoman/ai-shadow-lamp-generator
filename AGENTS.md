# Engineering Governance & Invariants (`ai-shadow-lamp-generator` / `silhouette-forge`)

This repository generates 3D-printable shadow projection lamps from 2D images or silhouettes. Every agent, script, and pipeline stage MUST uphold the physical, geometric, optical, and operational invariants below.

---

## 1. Units & Coordinate Frame
- **Millimeters everywhere**: All linear dimensions use millimeters (`_mm`). All angles explicitly specify `_deg` or `_rad`. Never mix inches or normalized coordinates into physical CAD builders.
- **Bed seating (`Z >= 0`)**: Every printable mesh MUST rest flat on the build plate with `min_z == 0.0` (`Z >= 0` everywhere) and `+Z` pointing upward.
- **Optical projection frame**:
  - Point-source / compact LED emitter sits at `L = (0, 0, Z_led)`.
  - Projection wall sits in front of the lamp at `Y = +D_wall` (`+Y` normal facing away from the LED toward the wall).
  - Wall-plane 2D coordinates: `u = +X` (right), `v = -Z` (downward, matching image row order), forming a right-handed frame with wall normal `n = u × v = +Y`.

---

## 2. Strict 2-Manifold & Printability Rules
Every exported STL/3MF part MUST pass all geometric checks before export or promotion:
- `is_watertight == True`
- `is_winding_consistent == True`
- `volume > 0`
- Zero degenerate (zero-area) faces and zero NaN/Inf vertices.
- **No floating islands**: `connected_components == 1` per printable part (`len(mesh.split(only_watertight=False)) == 1`).
  - In `split-parts` assembly mode, `shade.stl` and `base.stl` are two separate single-component printable bodies (packaged together in `lamp_assembly.3mf`).
  - In `single-body` mode, `lamp_single_body.stl` MUST be fused into a single connected component (`connected_components == 1`).
- **Auto-bridging of internal islands**: Any disconnected foreground/solid region inside a cutout stencil (e.g., an eye, inner ring, or floating detail) MUST be connected to the main solid frame by solid structural bridges with `min_bridge_width_mm >= 1.2` (4-connected component analysis + shortest-path bridging).

---

## 3. Design for Manufacturing (DFM) Defaults & Safety
- **Wall thickness**: `wall_thickness_mm >= 1.2` (default `1.6 mm`, corresponding to 4 perimeters with a standard `0.4 mm` nozzle so matte black PLA blocks stray light without light bleed).
- **Slip-fit assembly clearance**: `0.25 mm` radial/interlocking clearance between shade and base in `split-parts` mode (`0.0 mm` / deliberate overlap in `single-body` mode to guarantee boolean fusion).
- **Thermal clearance**: Minimum `>= 10.0 mm` distance between the LED emitter envelope and surrounding PLA shade walls.
- **LED-only safety invariant**: Designs are strictly for low-heat LED emitters (see `source/presets/led_presets.yaml`: `led_tealight_38mm`, `bambu_led_kit_mh001`, `point_led_5mm`). **Never** design for or recommend wax candles, halogen bulbs, or open flames (PLA softens around `55 °C`).

---

## 4. Inverse Optical Projection & Quality Gate
- **Ray-aligned cutouts**: Cutouts through curved (`cylinder`) or flat (`box`) lamp walls MUST be carved via **truncated 3D ray frustums** anchored at `L` (`V_near` inside inner wall, `V_far` outside outer wall) and subtracted in batch with `manifold3d`. **Never** use naive wall-normal extrusion, which distorts off-axis shadows and introduces self-shadowing artifacts.
- **Release optical gate**: Forward ray-cast shadow simulation MUST achieve `stencil_iou >= 0.92` against the bridged stencil mask (`mask_bridged.png`).

---

## 5. Asset Lifecycle & Promotion Flow
```text
source/  --->  outputs/<run_id>/  --->  production/<name>/
```
- `source/`: Input artwork, prompt templates (`source/prompts/`), and hardware presets (`source/presets/led_presets.yaml`).
- `outputs/<run_id>/`: Ephemeral run artifacts (`mask_raw.png`, `mask_bridged.png`, `shadow_preview.png`, `unfolded_stencil.svg`, `shade.stl`, `base.stl`, `lamp_assembly.3mf` or `lamp_single_body.stl`, `report.json`).
- `production/<name>/`: Curated, verified, print-ready releases.
- **Never write directly to `production/`** during generation. Only promote a validated run from `outputs/<run_id>/` via `ai-shadow-lamp promote` (or `POST /api/runs/{run_id}/promote`).

---

## 6. CLI & Verification Commands
- Dual CLI entrypoints (identical behavior): `ai-shadow-lamp` and `silhouette-forge`.
- Run tests: `uv run pytest -v`
- Run linter: `uv run ruff check pipeline tests`
- Do not modify `pyproject.toml`, `.gitignore`, `models/registry.yaml`, or `source/presets/led_presets.yaml` without explicit task authorization.
