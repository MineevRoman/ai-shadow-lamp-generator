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


def repair_connectivity(
    solid_mask_in: np.ndarray,
    wall_px_mm: float,
    min_bridge_width_mm: float = 1.4,
    min_feature_area_mm2: float = 1.2,
    border_px: int = 2,
    max_bridges: int = 200,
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

    # Guarantee outer border stays solid and connected to the surrounding lamp body.
    b = max(2, border_px)
    solid[:b, :] = 1
    solid[-b:, :] = 1
    solid[:, :b] = 1
    solid[:, -b:] = 1

    # Gentle morphological cleanup using a 4-connected cross kernel.
    solid = cv2.morphologyEx(solid, cv2.MORPH_CLOSE, FOUR_CONN, iterations=1)
    solid = cv2.morphologyEx(solid, cv2.MORPH_OPEN, FOUR_CONN, iterations=1)
    solid[:b, :] = 1
    solid[-b:, :] = 1
    solid[:, :b] = 1
    solid[:, -b:] = 1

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
    main_label = int(solid_labels[0, 0])
    removed_specks = 0
    if n_solid > 1:
        counts = np.bincount(solid_labels.ravel())
        for sid in range(1, n_solid + 1):
            if sid != main_label and counts[sid] < min_feature_px:
                solid[solid_labels == sid] = 0
                removed_specks += 1

    # 3. Iteratively bridge remaining floating solid islands via shortest Euclidean path.
    solid_labels, n_solid = label(solid == 1, structure=FOUR_CONN)
    initial_islands = max(0, n_solid - 1)
    # Thickness >= 3 px guarantees 4-connected overlap along diagonal bridge segments.
    bridge_px = max(3, int(math.ceil(min_bridge_width_mm / wall_px_mm)))
    bridges_added = 0

    while n_solid > 1 and bridges_added < max_bridges:
        main_label = int(solid_labels[0, 0])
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

        # Re-keep border invariant just in case.
        solid[:b, :] = 1
        solid[-b:, :] = 1
        solid[:, :b] = 1
        solid[:, -b:] = 1

        solid_labels, n_solid = label(solid == 1, structure=FOUR_CONN)

    remaining_islands = max(0, n_solid - 1)
    cutout_mask = (1 - solid).astype(np.uint8)
    cutout_ratio = float(np.mean(cutout_mask))
    if cutout_ratio < 0.005 or cutout_ratio > 0.90:
        raise ValueError(
            f"Cutout ratio ({cutout_ratio * 100:.2f}%) is outside printable range [0.5%, 90%]. "
            "Check threshold, polarity, or min_bridge_width_mm."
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
