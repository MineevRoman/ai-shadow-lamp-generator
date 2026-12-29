"""Convert binary cutout masks to oriented Shapely polygons in wall coordinates."""

from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.ops import unary_union


def _pixel_ring_to_wall(
    contour: np.ndarray,
    resolution: int,
    proj_width_mm: float,
    proj_height_mm: float,
) -> list[tuple[float, float]]:
    """Map pixel coordinates (col, row) to wall plane (u, v) in millimeters.

    Wall plane convention at Y = +D_wall, centered at (0, D_wall, led_z_mm):
      - u along e_u = +X (left-to-right when standing at LED facing +Y)
      - v along e_v = -Z (top-to-bottom so row=0 sits at Z = led_z + H/2)
      - Right-handed normal: e_u x e_v = (1, 0, 0) x (0, 0, -1) = (0, +1, 0) = +Y
    """
    pts = contour.reshape(-1, 2).astype(np.float64)
    u = ((pts[:, 0] + 0.5) / resolution - 0.5) * proj_width_mm
    v = ((pts[:, 1] + 0.5) / resolution - 0.5) * proj_height_mm
    return list(zip(u.tolist(), v.tolist(), strict=True))


def _ensure_polygons(geom: object, min_area_mm2: float) -> list[Polygon]:
    """Flatten arbitrary Shapely geometry into clean, non-degenerate Polygons."""
    result: list[Polygon] = []
    if isinstance(geom, Polygon):
        if geom.is_valid and geom.area > min_area_mm2:
            result.append(geom)
    elif isinstance(geom, MultiPolygon):
        for poly in geom.geoms:
            if poly.is_valid and poly.area > min_area_mm2:
                result.append(poly)
    elif hasattr(geom, "geoms"):
        for part in geom.geoms:
            result.extend(_ensure_polygons(part, min_area_mm2))
    return result


def vectorize_cutouts(
    cutout_mask: np.ndarray,
    proj_width_mm: float,
    proj_height_mm: float | None = None,
    simplify_tolerance_wall_mm: float = 0.5,
    min_area_mm2: float = 0.25,
) -> list[Polygon]:
    """Extract hierarchical Shapely polygons (with optional holes) for cutout regions."""
    if cutout_mask.ndim != 2 or cutout_mask.shape[0] != cutout_mask.shape[1]:
        raise ValueError("cutout_mask must be a square 2D array")

    size = cutout_mask.shape[0]
    height_mm = proj_width_mm if proj_height_mm is None else proj_height_mm
    # Sub-pixel 4x bilinear upscale + gentle Gaussian anti-aliasing converts jagged 1-px
    # staircases into smooth laser-cut contours while keeping boundary shift < 0.15 px.
    up = 4
    size_up = size * up
    mask_u8 = (cutout_mask > 0).astype(np.uint8) * 255
    upscaled = cv2.resize(mask_u8, (size_up, size_up), interpolation=cv2.INTER_LINEAR)
    smoothed = cv2.GaussianBlur(upscaled, (5, 5), sigmaX=1.2, sigmaY=1.2)
    binary = (smoothed >= 127).astype(np.uint8)

    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return []

    wall_px_mm = proj_width_mm / float(size)
    eff_simplify_mm = max(simplify_tolerance_wall_mm, 0.35 * wall_px_mm)

    hier = hierarchy[0]
    polygons: list[Polygon] = []

    for idx, cnt in enumerate(contours):
        # RETR_CCOMP: parent == -1 denotes an outer cutout shell.
        if hier[idx][3] != -1 or len(cnt) < 3:
            continue

        shell = _pixel_ring_to_wall(cnt, size_up, proj_width_mm, height_mm)
        holes: list[list[tuple[float, float]]] = []
        child_idx = int(hier[idx][2])
        while child_idx != -1:
            child_cnt = contours[child_idx]
            if len(child_cnt) >= 3:
                holes.append(_pixel_ring_to_wall(child_cnt, size_up, proj_width_mm, height_mm))
            child_idx = int(hier[child_idx][0])

        poly = Polygon(shell=shell, holes=holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if eff_simplify_mm > 0.0:
            poly = poly.simplify(eff_simplify_mm, preserve_topology=True)
            if not poly.is_valid:
                poly = poly.buffer(0)

        polygons.extend(_ensure_polygons(poly, min_area_mm2))

    if not polygons:
        return []

    # Eliminate zero-width / sub-0.1 mm pinch corners between adjacent cutouts so
    # 3D boolean subtraction stays strictly 2-manifold even after float32 STL welding.
    r_pinch = max(0.20, simplify_tolerance_wall_mm * 0.4)
    merged = (
        unary_union(polygons)
        .buffer(r_pinch, quad_segs=2)
        .buffer(-2.0 * r_pinch, quad_segs=2)
        .buffer(r_pinch, quad_segs=2)
    )
    return _ensure_polygons(merged, min_area_mm2)
