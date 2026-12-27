"""360-degree wall-mounted halo shade with closed glare-shield cap and twist-lock bayonet."""

from __future__ import annotations

import math

import numpy as np
import trimesh
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig
from pipeline.geometry.manifold_ops import boolean_subtract_many, boolean_union_many
from pipeline.geometry.optics import build_wall_mount_frustum_mesh


def _make_arc_box(
    r_in: float,
    r_out: float,
    z_min: float,
    z_max: float,
    angle_start_deg: float,
    angle_end_deg: float,
    segments: int = 8,
) -> trimesh.Trimesh:
    """Create a watertight radial arc-sector wedge prism around the Z axis."""
    angles = np.linspace(math.radians(angle_start_deg), math.radians(angle_end_deg), segments + 1)
    pts_2d: list[tuple[float, float]] = []
    for a in angles:
        pts_2d.append((r_out * math.cos(a), r_out * math.sin(a)))
    for a in reversed(angles):
        pts_2d.append((r_in * math.cos(a), r_in * math.sin(a)))
    poly = Polygon(pts_2d)
    height = z_max - z_min
    mesh = trimesh.creation.extrude_polygon(poly, height=height)
    mesh.apply_translation([0.0, 0.0, z_min])
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def _build_bayonet_grooves(
    r_collar_out: float,
    z_bottom: float,
    groove_depth_mm: float = 1.3,
) -> list[trimesh.Trimesh]:
    """Build 3 L-shaped twist-lock bayonet groove cutters at 30, 150, 270 deg."""
    r_in = r_collar_out - groove_depth_mm
    r_out = r_collar_out + 0.6
    cutters: list[trimesh.Trimesh] = []
    for base_deg in (30.0, 150.0, 270.0):
        # Axial entry slot open at the rear rim
        cutters.append(
            _make_arc_box(
                r_in=r_in,
                r_out=r_out,
                z_min=z_bottom - 0.6,
                z_max=z_bottom + 5.8,
                angle_start_deg=base_deg - 7.0,
                angle_end_deg=base_deg + 7.0,
                segments=6,
            )
        )
        # Circumferential twist-lock pocket (18 deg rotation locks behind shoulder)
        cutters.append(
            _make_arc_box(
                r_in=r_in,
                r_out=r_out,
                z_min=z_bottom + 2.4,
                z_max=z_bottom + 5.8,
                angle_start_deg=base_deg - 7.0,
                angle_end_deg=base_deg + 25.0,
                segments=10,
            )
        )
    return cutters


def build_wall_mount_shade(
    cutout_polygons: list[Polygon],
    cfg: LampGeometryConfig,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh, np.ndarray]:
    """Build a 360-degree wall-mount halo shade returning (world, print, print_to_world)."""
    r_in = cfg.inner_radius_mm
    r_out = cfg.outer_radius_mm
    z_top = cfg.total_height_mm
    cap_t = cfg.front_cap_thickness_mm
    plate_h = cfg.wall_mount_plate_height_mm
    sections = cfg.cylinder_sections

    if cfg.assembly_mode == "split-parts":
        z_bottom = plate_h + 0.4
        shade_h = z_top - z_bottom

        drum = trimesh.creation.annulus(
            r_min=r_in, r_max=r_out, height=shade_h, sections=sections
        )
        drum.apply_translation([0.0, 0.0, z_bottom + shade_h / 2.0])

        # Closed front glare-shield cap (keeps direct LED beam off viewer's eyes)
        front_cap = trimesh.creation.cylinder(
            radius=r_out, height=cap_t, sections=sections
        )
        front_cap.apply_translation([0.0, 0.0, z_top - cap_t / 2.0])

        # Thickened rear bayonet collar + 45 deg transition cone to avoid overhang
        r_collar = r_out + 1.4
        collar_top = max(z_bottom + 7.2, cfg.bottom_collar_height_mm)
        collar_h = collar_top - z_bottom
        collar = trimesh.creation.annulus(
            r_min=r_in, r_max=r_collar, height=collar_h, sections=sections
        )
        collar.apply_translation([0.0, 0.0, z_bottom + collar_h / 2.0])

        # 45 deg conical fillet above collar so inverted printing requires zero supports
        cone_h = 1.4
        angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
        outer_bot = np.column_stack([r_collar * np.cos(angles), r_collar * np.sin(angles)])
        outer_top = np.column_stack([r_out * np.cos(angles), r_out * np.sin(angles)])
        inner_bot = np.column_stack([r_in * np.cos(angles), r_in * np.sin(angles)])
        z0 = collar_top
        z1 = collar_top + cone_h
        verts = np.vstack(
            [
                np.column_stack([outer_bot, np.full(sections, z0)]),
                np.column_stack([outer_top, np.full(sections, z1)]),
                np.column_stack([inner_bot, np.full(sections, z0)]),
                np.column_stack([inner_bot, np.full(sections, z1)]),
            ]
        )
        faces: list[list[int]] = []
        for i in range(sections):
            j = (i + 1) % sections
            ob0, ob1 = i, j
            ot0, ot1 = sections + i, sections + j
            ib0, ib1 = 2 * sections + i, 2 * sections + j
            it0, it1 = 3 * sections + i, 3 * sections + j
            # Outer slope
            faces.append([ob0, ob1, ot1])
            faces.append([ob0, ot1, ot0])
            # Inner vertical
            faces.append([ib0, it1, ib1])
            faces.append([ib0, it0, it1])
            # Bottom cap
            faces.append([ib0, ib1, ob1])
            faces.append([ib0, ob1, ob0])
            # Top cap
            faces.append([it0, ot1, it1])
            faces.append([it0, ot0, ot1])
        taper = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces), process=True)
        if taper.volume < 0.0:
            taper.invert()

        raw_shell = boolean_union_many([drum, front_cap, collar, taper])
        bayonet_cutters = _build_bayonet_grooves(r_collar_out=r_collar, z_bottom=z_bottom)
        shell = boolean_subtract_many(raw_shell, bayonet_cutters, repeat_count=1)
    else:
        # single-body: overlap bottom into solid backplate; conical inner vault under front cap
        z_bottom = plate_h - 1.5
        shade_h = z_top - z_bottom

        drum = trimesh.creation.annulus(
            r_min=r_in, r_max=r_out, height=shade_h, sections=sections
        )
        drum.apply_translation([0.0, 0.0, z_bottom + shade_h / 2.0])

        front_cap = trimesh.creation.cylinder(
            radius=r_out, height=cap_t, sections=sections
        )
        front_cap.apply_translation([0.0, 0.0, z_top - cap_t / 2.0])

        # Build 45 deg inner support-free vault transitioning from r_in down to <= 12 mm flat roof
        z_ceil = z_top - cap_t
        max_vault_h = max(4.0, (z_ceil - (cfg.led_z_mm + 10.0)))
        vault_h = min(r_in - 12.0, max_vault_h)
        vault_r_top = max(8.0, r_in - vault_h)
        vault_parts: list[trimesh.Trimesh] = [drum, front_cap]
        if vault_h >= 2.0:
            angles = np.linspace(0.0, 2.0 * math.pi, sections, endpoint=False)
            z0 = z_ceil - vault_h
            z1 = z_ceil + 0.1
            v_ob = np.column_stack(
                [r_out * np.cos(angles), r_out * np.sin(angles), np.full(sections, z0)]
            )
            v_ot = np.column_stack(
                [r_out * np.cos(angles), r_out * np.sin(angles), np.full(sections, z1)]
            )
            v_ib = np.column_stack(
                [r_in * np.cos(angles), r_in * np.sin(angles), np.full(sections, z0)]
            )
            v_it = np.column_stack(
                [vault_r_top * np.cos(angles), vault_r_top * np.sin(angles), np.full(sections, z1)]
            )
            v_all = np.vstack([v_ob, v_ot, v_ib, v_it])
            v_faces: list[list[int]] = []
            for i in range(sections):
                j = (i + 1) % sections
                ob0, ob1 = i, j
                ot0, ot1 = sections + i, sections + j
                ib0, ib1 = 2 * sections + i, 2 * sections + j
                it0, it1 = 3 * sections + i, 3 * sections + j
                v_faces.append([ob0, ob1, ot1])
                v_faces.append([ob0, ot1, ot0])
                v_faces.append([ib0, it1, ib1])
                v_faces.append([ib0, it0, it1])
                v_faces.append([ib0, ib1, ob1])
                v_faces.append([ib0, ob1, ob0])
                v_faces.append([it0, ot1, it1])
                v_faces.append([it0, ot0, ot1])
            vault = trimesh.Trimesh(vertices=v_all, faces=np.asarray(v_faces), process=True)
            if vault.volume < 0.0:
                vault.invert()
            vault_parts.append(vault)
        shell = boolean_union_many(vault_parts)

    min_halo_r = cfg.wall_mount_inner_halo_radius_mm
    max_halo_r = cfg.projection_width_mm / 2.0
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
    shade_world = boolean_subtract_many(shell, cutters, repeat_count=cfg.repeat_count)

    if cfg.assembly_mode == "split-parts":
        # Flip upside down so flat outer glare-shield cap sits on build plate Z=0 (zero supports)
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
