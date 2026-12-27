"""Rectangular box shade generator using manifold ray-frustum subtraction."""

from __future__ import annotations

import trimesh
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig
from pipeline.geometry.manifold_ops import boolean_subtract_many
from pipeline.geometry.optics import build_ray_frustum_mesh


def build_box_shade(
    cutout_polygons: list[Polygon],
    cfg: LampGeometryConfig,
) -> trimesh.Trimesh:
    """Build a watertight hollow rectangular sleeve shade in assembled world coordinates."""
    z_bottom = cfg.shade_world_z_bottom_mm
    shade_height = cfg.total_height_mm - z_bottom
    outer_w = 2.0 * cfg.outer_radius_mm
    inner_w = 2.0 * cfg.inner_radius_mm

    outer_box = trimesh.creation.box(extents=[outer_w, outer_w, shade_height])
    outer_box.apply_translation([0.0, 0.0, z_bottom + shade_height / 2.0])

    inner_box = trimesh.creation.box(extents=[inner_w, inner_w, shade_height + 4.0])
    inner_box.apply_translation([0.0, 0.0, z_bottom + shade_height / 2.0])

    shell = boolean_subtract_many(outer_box, [inner_box], repeat_count=1)

    cutters = [
        build_ray_frustum_mesh(
            poly=poly,
            led_z_mm=cfg.led_z_mm,
            wall_distance_mm=cfg.wall_distance_mm,
            inner_radius_mm=cfg.inner_radius_mm,
            max_wall_radius_mm=cfg.max_wall_radius_mm,
        )
        for poly in cutout_polygons
    ]
    return boolean_subtract_many(shell, cutters, repeat_count=cfg.repeat_count)
