"""Cylindrical lamp shade generator using manifold ray-frustum subtraction."""

from __future__ import annotations

import trimesh
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig
from pipeline.geometry.manifold_ops import boolean_subtract_many
from pipeline.geometry.optics import build_ray_frustum_mesh


def build_cylinder_shade(
    cutout_polygons: list[Polygon],
    cfg: LampGeometryConfig,
) -> trimesh.Trimesh:
    """Build a watertight hollow cylindrical shade in assembled world coordinates."""
    z_bottom = cfg.shade_world_z_bottom_mm
    shade_height = cfg.total_height_mm - z_bottom

    shell = trimesh.creation.annulus(
        r_min=cfg.inner_radius_mm,
        r_max=cfg.outer_radius_mm,
        height=shade_height,
        sections=cfg.cylinder_sections,
    )
    shell.apply_translation([0.0, 0.0, z_bottom + shade_height / 2.0])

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
