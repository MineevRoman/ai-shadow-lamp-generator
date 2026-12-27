"""4-connected floating island detection and shortest-path auto-bridging."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt, label

FOUR_CONN = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)


@dataclass(slots=True)
class ConnectivityResult:
    """Topology-repaired stencil masks and diagnostic counts."""

    solid_mask: np.ndarray  # uint8 (N, N), 1 = solid plastic, 0 = cutout
    cutout_mask: np.ndarray  # uint8 (N, N), 1 = cutout, 0 = solid plastic
    bridges_mask: np.ndarray  # uint8 (N, N), 1 = pixels added by auto-bridging
    initial_islands: int
    bridges_added: int
    removed_pinholes: int
    removed_specks: int
    remaining_islands: int


def find_optimal_lamp_center(
    solid_mask: np.ndarray,
    search_x: tuple[float, float] = (0.25, 0.75),
    search_y: tuple[float, float] = (0.25, 0.78),
) -> tuple[float, float, float]:
    """Find normalized (x, y) of the largest unbroken dark solid region for lamp placement.

    Works identically for both dark_shadow (finds dark chest/torso) and light_silhouette
    (finds largest dark empty pocket inside/around the glowing emblem). Returns
    (center_x_norm, center_y_norm, free_radius_ratio).
    """
    h, w = solid_mask.shape[:2]
    dark = solid_mask > 0
    dist = distance_transform_edt(dark)
    x0, x1 = int(round(w * search_x[0])), int(round(w * search_x[1]))
    y0, y1 = int(round(h * search_y[0])), int(round(h * search_y[1]))
    region = np.zeros_like(dark, dtype=bool)
    region[y0:y1, x0:x1] = True
    masked = np.where(region, dist, -1.0)
    best_flat = int(np.argmax(masked))
    by, bx = np.unravel_index(best_flat, solid_mask.shape)
    free_r = float(dist[by, bx]) / float(max(h, w))
    if free_r <= 0.0:
        return 0.5, 0.5, 0.0
    return round(float(bx) / float(w), 4), round(float(by) / float(h), 4), round(free_r, 4)


def repair_connectivity(
    solid_mask_in: np.ndarray,
    wall_px_mm: float,
    min_bridge_width_mm: float = 1.4,
    min_feature_area_mm2: float = 1.2,
    border_px: int = 2,
    max_bridges: int = 200,
    no_bridges: bool = False,
    seam_stitch_px: int = 0,
    open_crown: bool = False,
) -> ConnectivityResult:
    """Clean tiny noise features and bridge every floating solid island to the frame.

    Uses strict 4-connectivity matching the mesh extrusion topology so diagonal
    pixel contact never masquerades as a structural connection.
    """
    if solid_mask_in.ndim != 2 or solid_mask_in.shape[0] != solid_mask_in.shape[1]:
        raise ValueError("solid_mask_in must be a square 2D array")
    if wall_px_mm <= 0.0:
        raise ValueError("wall_px_mm must be positive")

    solid = (solid_mask_in > 0).astype(np.uint8).copy()
    bridges_mask = np.zeros_like(solid, dtype=np.uint8)

    # Guarantee outer border stays solid unless in open_crown mode (anchored at center lamp body).
    b = max(2, border_px)
    if not open_crown:
        solid[:b, :] = 1
        solid[-b:, :] = 1
        solid[:, :b] = 1
        solid[:, -b:] = 1

    # Gentle morphological cleanup using a 4-connected cross kernel.
    if seam_stitch_px > 0:
        # Smoothly stitch narrow natural seams (e.g. armor plates, brow-to-temple gaps)
        k_size = max(3, int(seam_stitch_px) | 1)
        stitch_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_size, k_size))
        solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, stitch_kernel, iterations=1)
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, FOUR_CONN, iterations=1)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, FOUR_CONN, iterations=1)
    if not open_crown:
        solid[:b, :] = 1
        solid[-b:, :] = 1
        solid[:, :b] = 1
        solid[:, -b:] = 1
    else:
        # Keep outer 2px border strictly open (0) so outer crown cuts cleanly to infinity
        solid[:2, :] = 0
        solid[-2:, :] = 0
        solid[:, :2] = 0
        solid[:, -2:] = 0

    px_area_mm2 = wall_px_mm * wall_px_mm
    min_feature_px = max(4, int(math.ceil(min_feature_area_mm2 / px_area_mm2)))

    # 1. Remove tiny cutout pinholes (0-regions too small to transmit meaningful light).
    cutout_labels, n_cutout = label(solid == 0, structure=FOUR_CONN)
    removed_pinholes = 0
    if n_cutout > 0:
        counts = np.bincount(cutout_labels.ravel())
        for cid in range(1, n_cutout + 1):
            if counts[cid] < min_feature_px:
                solid[cutout_labels == cid] = 1
                removed_pinholes += 1

    # 2. Remove tiny disconnected solid specks (dust floating in open space).
    solid_labels, n_solid = label(solid == 1, structure=FOUR_CONN)
    mid = solid.shape[0] // 2
    anchor_label = int(solid_labels[mid, mid]) if open_crown else int(solid_labels[0, 0])
    removed_specks = 0
    if no_bridges and n_solid > 1:
        # KINO-style clean silhouette mode: keep ONLY the main anchor(s) and drop detached islands
        keep_labels = {anchor_label} if anchor_label > 0 else set()
        if not open_crown:
            center_label = int(solid_labels[mid, mid])
            if center_label > 0:
                keep_labels.add(center_label)
        for sid in range(1, n_solid + 1):
            if sid not in keep_labels:
                solid[solid_labels == sid] = 0
                removed_specks += 1
    elif n_solid > 1:
        counts = np.bincount(solid_labels.ravel())
        for sid in range(1, n_solid + 1):
            if sid != anchor_label and counts[sid] < min_feature_px:
                solid[solid_labels == sid] = 0
                removed_specks += 1

    # 3. Iteratively bridge remaining floating solid islands via shortest Euclidean path.
    solid_labels, n_solid = label(solid == 1, structure=FOUR_CONN)
    initial_islands = max(0, n_solid - 1)
    # Thickness >= 3 px guarantees 4-connected overlap along diagonal bridge segments.
    bridge_px = max(3, int(math.ceil(min_bridge_width_mm / wall_px_mm)))
    bridges_added = 0

    while n_solid > 1 and bridges_added < max_bridges:
        main_label = int(solid_labels[mid, mid]) if open_crown else int(solid_labels[0, 0])
        attached = solid_labels == main_label
        unattached = (solid == 1) & (~attached)
        if not np.any(unattached):
            break

        dist, indices = distance_transform_edt(~attached, return_indices=True)
        masked_dist = np.where(unattached, dist, np.inf)
        flat_idx = int(np.argmin(masked_dist))
        r_src, c_src = np.unravel_index(flat_idx, solid.shape)
        r_dst = int(indices[0, r_src, c_src])
        c_dst = int(indices[1, r_src, c_src])

        before = solid.copy()
        cv2.line(solid, (c_src, r_src), (c_dst, r_dst), color=1, thickness=bridge_px)
        added = (solid == 1) & (before == 0)
        bridges_mask[added] = 1
        bridges_added += 1

        if not open_crown:
            solid[:b, :] = 1
            solid[-b:, :] = 1
            solid[:, :b] = 1
            solid[:, -b:] = 1

        solid_labels, n_solid = label(solid == 1, structure=FOUR_CONN)

    remaining_islands = max(0, n_solid - 1)
    cutout_mask = (1 - solid).astype(np.uint8)
    cutout_ratio = float(np.mean(cutout_mask))
    max_cutout = 0.985 if open_crown else 0.90
    if cutout_ratio < 0.005 or cutout_ratio > max_cutout:
        raise ValueError(
            f"Cutout ratio ({cutout_ratio * 100:.2f}%) is outside printable range "
            f"[0.5%, {max_cutout * 100:.1f}%]. Check threshold, polarity, or min_bridge_width_mm."
        )

    return ConnectivityResult(
        solid_mask=solid,
        cutout_mask=cutout_mask,
        bridges_mask=bridges_mask,
        initial_islands=initial_islands,
        bridges_added=bridges_added,
        removed_pinholes=removed_pinholes,
        removed_specks=removed_specks,
        remaining_islands=remaining_islands,
    )
