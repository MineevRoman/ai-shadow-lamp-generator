"""Low-profile rectangular wall-mounted shadow box shade (360-deg open-halo projection)."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig
from pipeline.geometry.manifold_ops import boolean_subtract_many, boolean_union_many
from pipeline.geometry.optics import build_wall_mount_frustum_mesh


def _make_hollow_box(
    outer_w: float,
    outer_h: float,
    inner_w: float,
    inner_h: float,
    z_min: float,
    z_max: float,
) -> trimesh.Trimesh:
    """Create a watertight hollow rectangular tube spanning [z_min, z_max]."""
    ox, oy = outer_w / 2.0, outer_h / 2.0
    ix, iy = inner_w / 2.0, inner_h / 2.0
    exterior = [(-ox, -oy), (ox, -oy), (ox, oy), (-ox, oy)]
    interior = [(-ix, -iy), (-ix, iy), (ix, iy), (ix, -iy)]
    poly = Polygon(exterior, [interior])
    mesh = trimesh.creation.extrude_polygon(poly, height=z_max - z_min)
    mesh.apply_translation([0.0, 0.0, z_min])
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def build_wall_round_shade(
    cutout_polygons: list[Polygon],
    cfg: LampGeometryConfig,
    open_crown: bool = False,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray]:
    """Build a slim flush round cylindrical wall-mounted shade (zero external flange).

    When open_crown=True (dark_shadow mode), the upper rim is left open so light floods
    the entire wall freely across 360 deg with zero dark outer halo ring and zero bridges
    to the outer edge; the shade prints upright on Z=0 with zero supports.
    """
    r_in = cfg.inner_radius_mm
    r_out = cfg.outer_radius_mm
    max_halo_r = cfg.projection_width_mm / 2.0
    if open_crown:
        # Height strictly below the ray to the outer canvas edge so top cuts completely open
        z_edge = cfg.led_z_mm * (1.0 - r_out / max(r_out + 5.0, max_halo_r))
        z_top = max(cfg.bottom_collar_height_mm + 4.0, z_edge - 0.5)
    else:
        z_top = cfg.total_height_mm
    cap_t = cfg.front_cap_thickness_mm
    sections = cfg.cylinder_sections

    drum = trimesh.creation.annulus(r_min=r_in, r_max=r_out, height=z_top, sections=sections)
    drum.apply_translation([0.0, 0.0, z_top / 2.0])

    shell_parts = [drum]
    if not open_crown:
        front_cap = trimesh.creation.cylinder(radius=r_out, height=cap_t, sections=sections)
        front_cap.apply_translation([0.0, 0.0, z_top - cap_t / 2.0])
        shell_parts.append(front_cap)

    if cfg.assembly_mode == "split-parts":
        # Internal top (+Y) alignment key rib (protrudes 1.2 mm inward from r_in, z in [0, 8.0])
        # Keeps wall thickness >= 1.6 mm everywhere while locking upright orientation onto base.stl.
        key_rib = trimesh.creation.box(extents=[3.8, 2.0, 8.0])
        key_rib.apply_translation([0.0, r_in - 0.6, 4.0])
        shell_parts.append(key_rib)

    shell = boolean_union_many(shell_parts)

    min_halo_r = cfg.wall_mount_inner_halo_radius_mm
    cutters = [
        build_wall_mount_frustum_mesh(
            poly=poly,
            led_z_mm=cfg.led_z_mm,
            inner_radius_mm=r_in,
            outer_radius_mm=r_out,
            min_halo_radius_mm=min_halo_r,
            max_halo_radius_mm=max_halo_r,
        )
        for poly in cutout_polygons
    ]
    shade_world = boolean_subtract_many(shell, cutters, repeat_count=1)

    if cfg.assembly_mode == "split-parts" and not open_crown:
        rot = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
        rotated = shade_world.copy()
        rotated.apply_transform(rot)
        z_shift = -float(rotated.bounds[0, 2])
        trans = trimesh.transformations.translation_matrix([0.0, 0.0, z_shift])
        world_to_print = trans @ rot
        print_to_world = np.linalg.inv(world_to_print)
        shade_print = shade_world.copy()
        shade_print.apply_transform(world_to_print)
    else:
        z_shift = -float(shade_world.bounds[0, 2])
        world_to_print = trimesh.transformations.translation_matrix([0.0, 0.0, z_shift])
        print_to_world = np.linalg.inv(world_to_print)
        shade_print = shade_world.copy()
        shade_print.apply_transform(world_to_print)

    return shade_world, shade_print, print_to_world


def build_wall_box_shade(
    cutout_polygons: list[Polygon],
    cfg: LampGeometryConfig,
    open_crown: bool = False,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray]:
    """Build a slim rectangular wall-mounted shadow box shade.

    The shade slides directly over the internal flush-mounted backplate (zero external flange),
    so the physical box merges cleanly into dark central shadow regions (KINO-style wall lamp).
    """
    inner_w = 2.0 * cfg.wall_box_inner_half_x_mm
    inner_h = 2.0 * cfg.wall_box_inner_half_y_mm
    outer_w = 2.0 * cfg.wall_box_outer_half_x_mm
    outer_h = 2.0 * cfg.wall_box_outer_half_y_mm
    max_halo_r = cfg.projection_width_mm / 2.0
    outer_diag_r = math.hypot(cfg.wall_box_outer_half_x_mm, cfg.wall_box_outer_half_y_mm)
    if open_crown:
        r_box_side = max(cfg.wall_box_outer_half_x_mm, cfg.wall_box_outer_half_y_mm)
        z_edge = cfg.led_z_mm * (1.0 - r_box_side / max(r_box_side + 5.0, max_halo_r))
        z_top = max(cfg.bottom_collar_height_mm + 4.0, z_edge - 0.15)
    else:
        z_top = cfg.total_height_mm
    cap_t = cfg.front_cap_thickness_mm

    z_bottom = 0.0
    walls = _make_hollow_box(
        outer_w=outer_w,
        outer_h=outer_h,
        inner_w=inner_w,
        inner_h=inner_h,
        z_min=z_bottom,
        z_max=z_top,
    )

    shell_parts = [walls]
    if not open_crown:
        front_cap = trimesh.creation.box(extents=[outer_w, outer_h, cap_t])
        front_cap.apply_translation([0.0, 0.0, z_top - cap_t / 2.0])
        shell_parts.append(front_cap)

    if cfg.assembly_mode == "split-parts":
        # Internal top (+Y) orientation key rib matching the base retention rim keyway
        key_rib = trimesh.creation.box(extents=[4.2, 2.0, 8.0])
        key_rib.apply_translation([0.0, cfg.wall_box_inner_half_y_mm - 0.6, 4.0])
        shell_parts.append(key_rib)

    shell = boolean_union_many(shell_parts)

    min_halo_r = min(cfg.wall_box_inner_shadow_half_x_mm, cfg.wall_box_inner_shadow_half_y_mm)
    inner_min_r = min(cfg.wall_box_inner_half_x_mm, cfg.wall_box_inner_half_y_mm)

    cutters = [
        build_wall_mount_frustum_mesh(
            poly=poly,
            led_z_mm=cfg.led_z_mm,
            inner_radius_mm=inner_min_r,
            outer_radius_mm=outer_diag_r,
            min_halo_radius_mm=min_halo_r,
            max_halo_radius_mm=max_halo_r,
        )
        for poly in cutout_polygons
    ]
    shade_world = boolean_subtract_many(shell, cutters, repeat_count=1)

    if cfg.assembly_mode == "split-parts" and not open_crown:
        # Flip upside down so flat front glare-shield cap sits on build plate Z=0 (zero supports)
        rot = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
        rotated = shade_world.copy()
        rotated.apply_transform(rot)
        z_shift = -float(rotated.bounds[0, 2])
        trans = trimesh.transformations.translation_matrix([0.0, 0.0, z_shift])
        world_to_print = trans @ rot
        print_to_world = np.linalg.inv(world_to_print)
        shade_print = shade_world.copy()
        shade_print.apply_transform(world_to_print)
    else:
        z_shift = -float(shade_world.bounds[0, 2])
        world_to_print = trimesh.transformations.translation_matrix([0.0, 0.0, z_shift])
        print_to_world = np.linalg.inv(world_to_print)
        shade_print = shade_world.copy()
        shade_print.apply_transform(world_to_print)

    return shade_world, shade_print, print_to_world
