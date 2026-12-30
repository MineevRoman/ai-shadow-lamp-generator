---
name: extract-silhouette
description: Extract, threshold, clean, and auto-bridge 2D silhouettes for 3D-printable shadow projection lamps using AI segmentation (isnet-general-use) or BT.709 luminance thresholding, 4-connected island detection, and shortest-path bridging.
---

# Extract Silhouette Runbook

Use this skill when converting a source photo, illustration, or line-art image into a print-ready, single-component binary stencil (`mask_bridged.png`).

## 1. Segmentation Mode Selection (`ai_mode`)
- **`auto`** (default): Inspect the input image. If it is already high-contrast / monochrome or has an explicit alpha mask, bypass heavy neural inference and apply **ITU-R BT.709 luminance thresholding** (`Y = 0.2126 R + 0.7152 G + 0.0722 B`). Otherwise run `rembg` background removal.
- **`always`**: Force AI foreground segmentation using `isnet-general-use` (`1024 px`, `onnxruntime-cpu`, configured in `models/registry.yaml`) before binarizing.
- **`never`**: Strictly use deterministic BT.709 luminance thresholding (plus optional `invert` flag). Useful for clean vector renders, SVG exports, and offline/CI runs.

## 2. Polarity & Inversion
- **`light_silhouette`** (default): The subject is carved out as a bright light aperture surrounded by an opaque lamp shade (`mask == 1` is cutout).
- **`dark_shadow`**: The subject stays solid/opaque inside an illuminated window so it casts a dark shadow on the wall (`mask == 1` is solid inside a bright cutout frame).
- Use `invert=True` when the source artwork is light-on-dark instead of dark-on-light.

## 3. 4-Connected Island Detection
- Evaluate solid regions (`solid_mask`) using **4-connectivity** (edge-adjacent pixels, not diagonal 8-connectivity, because diagonal corner touches produce zero-thickness non-manifold pinch points in 3D).
- Count components (`initial_islands`). Any solid island detached from the outer frame or primary solid body will fall off on the build plate or become a non-printable floating part (`connected_components > 1`).

## 4. Shortest-Path Auto-Bridging
- While disconnected solid islands remain:
  - Compute Euclidean distance transform / shortest pixel path from each isolated component to the nearest anchor component (starting with the border/frame).
  - Rasterize a solid structural bridge along the shortest path with width scaled from physical units so `min_bridge_width_mm >= 1.2` (for `0.4 mm` nozzle printability, >= 3 extrusion lines).
  - Re-verify 4-connectivity until only `1` solid component remains (`bridges_added` recorded in `report.json`).

## 5. Optional Radial Perspective Stroke Compensation (`radial_thicken_mm`)
Under central point-source projection, wall magnification scales linearly with radius `R` from the lamp center (`M(R) = R / r_panel`). Uniform lines in 2D artwork become thick near the lamp and fragile sub-nozzle hairs at the outer edge of the 3D-printed panels.
- Set `radial_thicken_mm` (e.g., `1.0`–`1.6 mm` via `--radial-thicken-mm`; default `0.0` = off) to keep inner strokes (`r_norm <= 0.25`) untouched while progressively thickening outer solid strokes toward the rim.

## 6. Review `mask_bridged.png`
Before proceeding to 3D projection:
1. Open `outputs/<run_id>/mask_raw.png` and `outputs/<run_id>/mask_bridged.png`.
2. Confirm no tiny dust speckles remain (morphological cleanup removes sub-printable noise).
3. Confirm every internal island (eyes, lettering counters, floating stars) is visibly linked by a clean, sturdy bridge (`>= 1.2 mm` physical equivalent) without obscuring key silhouette contours.
4. If the silhouette is noisy or overly intricate, clean the source artwork first using `source/prompts/silhouette_cleanup.md`.
