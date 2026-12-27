"""Parametric LED base enclosure built with build123d."""

from __future__ import annotations

import tempfile
from pathlib import Path

import trimesh
from build123d import (
    Align,
    Box,
    BuildPart,
    BuildSketch,
    Cylinder,
    Locations,
    Mode,
    Plane,
    Rot,
    export_stl,
    extrude,
)
from build123d import Polygon as BdPolygon

from pipeline.config import LampGeometryConfig, get_led_preset
from pipeline.geometry.manifold_ops import manifold_to_trimesh, trimesh_to_manifold


def build_wall_mount_base(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build a wall-mountable LED backplate with keyhole slot, M4 holes, and bayonet ring."""
    preset = get_led_preset(cfg.led_preset)
    plate_h = cfg.wall_mount_plate_height_mm
    r_collar = cfg.outer_radius_mm + 1.4
    r_ring_in = r_collar + cfg.clearance_mm
    r_ring_out = r_ring_in + 2.6
    flange_r = cfg.outer_radius_mm + 16.0

    pedestal_outer_r = preset.pocket_diameter_mm / 2.0 + 2.0
    target_pedestal_top = (
        cfg.led_z_mm - preset.emitter_offset_from_bottom_mm + preset.pocket_depth_mm
    )
    min_pedestal_top = plate_h + preset.pocket_depth_mm + 2.0
    pedestal_top_z = max(target_pedestal_top, min_pedestal_top)
    pedestal_h = pedestal_top_z - plate_h

    keyhole_y = cfg.outer_radius_mm + 9.8
    side_hole_x = cfg.outer_radius_mm + 10.0

    with BuildPart() as part:
        # 1. Wall mounting backplate disk at Z in [0, plate_h]
        Cylinder(
            radius=flange_r,
            height=plate_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )

        # 2. Split-parts twist-lock bayonet outer retention ring + 3 inward 45-deg lugs
        #    (built BEFORE the central LED pedestal so the ring's inner cut never hits the tower)
        if cfg.assembly_mode == "split-parts":
            ring_h = 7.5
            with Locations((0.0, 0.0, plate_h)):
                Cylinder(
                    radius=r_ring_out,
                    height=ring_h,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )
                Cylinder(
                    radius=r_ring_in,
                    height=ring_h + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

            lug_z0 = plate_h + 3.5
            lug_z1 = plate_h + 5.5
            lug_r_in = r_ring_in - 1.0
            lug_r_out = r_ring_in + 0.6
            for angle_deg in (30.0, 150.0, 270.0):
                with Locations(Rot(0.0, 0.0, angle_deg)):
                    with BuildSketch(Plane.XZ.offset(-3.1)):
                        BdPolygon(
                            [
                                (lug_r_out, lug_z0 - 1.6),
                                (lug_r_out, lug_z1),
                                (lug_r_in, lug_z1),
                                (lug_r_in, lug_z0),
                            ],
                            align=None,
                        )
                    extrude(amount=6.2, mode=Mode.ADD)

        # 3. Central LED pedestal rising from wall plate
        with Locations((0.0, 0.0, plate_h)):
            Cylinder(
                radius=pedestal_outer_r,
                height=pedestal_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )

        # 4. Recessed LED pocket at top of pedestal
        pocket_z = pedestal_top_z - preset.pocket_depth_mm
        with Locations((0.0, 0.0, pocket_z)):
            Cylinder(
                radius=preset.pocket_diameter_mm / 2.0,
                height=preset.pocket_depth_mm + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 5. Central vertical wire conduit connecting LED pocket down to rear cable channel
        conduit_r = (
            max(2.2, preset.pocket_diameter_mm / 2.0 + 0.2)
            if (cfg.assembly_mode == "single-body" and preset.pocket_diameter_mm <= 16.0)
            else 2.1
        )
        with Locations((0.0, 0.0, 0.0)):
            Cylinder(
                radius=conduit_r,
                height=pocket_z + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 6. Downward (-Y) rear cable routing channel flush against wall face Z in [0, 2.4]
        slot_len = flange_r + 2.0
        with Locations((0.0, -slot_len / 2.0, -0.1)):
            Box(
                4.8,
                slot_len,
                2.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 7. Top (+Y) keyhole hanger slot outside bayonet ring
        with Locations((0.0, keyhole_y - 1.4, -0.1)):
            Cylinder(
                radius=3.5,
                height=plate_h + 0.4,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, keyhole_y + 1.0, -0.1)):
            Box(
                4.0,
                4.8,
                plate_h + 0.4,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, keyhole_y + 0.5, -0.1)):
            Box(
                7.4,
                6.2,
                2.3,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 8. Left & right countersunk M4 mounting screw holes
        for sx in (-side_hole_x, side_hole_x):
            with Locations((sx, 0.0, -0.1)):
                Cylinder(
                    radius=2.2,
                    height=plate_h + 0.4,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((sx, 0.0, plate_h - 2.0)):
                Cylinder(
                    radius=4.0,
                    height=2.2,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_base.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
    return mesh


def build_wall_box_base(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build a flush internal rectangular backplate (zero external flange) for wall_box."""
    preset = get_led_preset(cfg.led_preset)
    plate_h = cfg.wall_mount_plate_height_mm
    clear = cfg.clearance_mm if cfg.assembly_mode == "split-parts" else -0.4
    base_w = 2.0 * (cfg.wall_box_inner_half_x_mm - clear)
    base_h_y = 2.0 * (cfg.wall_box_inner_half_y_mm - clear)

    pedestal_outer_r = preset.pocket_diameter_mm / 2.0 + 2.0
    target_pedestal_top = (
        cfg.led_z_mm - preset.emitter_offset_from_bottom_mm + preset.pocket_depth_mm
    )
    min_pedestal_top = plate_h + preset.pocket_depth_mm + 2.0
    pedestal_top_z = max(target_pedestal_top, min_pedestal_top)
    pedestal_h = pedestal_top_z - plate_h

    keyhole_y = base_h_y / 2.0 - 11.0
    side_hole_x = base_w / 2.0 - 9.0

    with BuildPart() as part:
        # 1. Flush internal backplate (fits strictly inside the rectangular box shade)
        Box(
            base_w,
            base_h_y,
            plate_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )

        # 1b. Internal retention rim (9.5 mm total height) with top (+Y) orientation keyway
        if cfg.assembly_mode == "split-parts":
            rim_h = 4.5
            rim_t = 2.4
            with Locations((0.0, 0.0, plate_h)):
                Box(
                    base_w,
                    base_h_y,
                    rim_h,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )
                Box(
                    base_w - 2.0 * rim_t,
                    base_h_y - 2.0 * rim_t,
                    rim_h + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Keyway slot at top (+Y) for the shade's internal alignment rib
            with Locations((0.0, base_h_y / 2.0 - 0.8, -0.1)):
                Box(
                    4.8,
                    3.2,
                    plate_h + rim_h + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        # 2. Central LED pedestal rising from backplate
        with Locations((0.0, 0.0, plate_h)):
            Cylinder(
                radius=pedestal_outer_r,
                height=pedestal_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )

        # 3. Recessed LED pocket at top of pedestal
        pocket_z = pedestal_top_z - preset.pocket_depth_mm
        with Locations((0.0, 0.0, pocket_z)):
            Cylinder(
                radius=preset.pocket_diameter_mm / 2.0,
                height=preset.pocket_depth_mm + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 4. Central vertical wire conduit connecting LED pocket down to rear cable channel
        with Locations((0.0, 0.0, 0.0)):
            Cylinder(
                radius=2.1,
                height=pocket_z + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 5. Downward (-Y) rear cable channel flush against wall face Z in [0, 2.4]
        slot_len = base_h_y / 2.0 + 2.0
        with Locations((0.0, -slot_len / 2.0, -0.1)):
            Box(
                4.8,
                slot_len,
                2.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 6. Internal top (+Y) keyhole hanger slot
        if keyhole_y > pedestal_outer_r + 6.5:
            with Locations((0.0, keyhole_y - 1.4, -0.1)):
                Cylinder(
                    radius=3.5,
                    height=plate_h + 0.4,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((0.0, keyhole_y + 1.0, -0.1)):
                Box(
                    4.0,
                    4.8,
                    plate_h + 0.4,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((0.0, keyhole_y + 0.5, -0.1)):
                Box(
                    7.4,
                    6.2,
                    2.3,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        # 7. Internal left & right countersunk M4 mounting holes
        if side_hole_x > pedestal_outer_r + 5.5:
            for sx in (-side_hole_x, side_hole_x):
                with Locations((sx, 0.0, -0.1)):
                    Cylinder(
                        radius=2.2,
                        height=plate_h + 0.4,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )
                with Locations((sx, 0.0, plate_h - 2.0)):
                    Cylinder(
                        radius=4.0,
                        height=2.2,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_box_base.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
    return mesh


def build_wall_round_base(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build a flush internal round backplate (zero external flange) for wall_round."""
    preset = get_led_preset(cfg.led_preset)
    plate_h = cfg.wall_mount_plate_height_mm
    clear = cfg.clearance_mm if cfg.assembly_mode == "split-parts" else -0.4
    base_r = cfg.inner_radius_mm - clear

    pedestal_outer_r = preset.pocket_diameter_mm / 2.0 + 2.0
    target_pedestal_top = (
        cfg.led_z_mm - preset.emitter_offset_from_bottom_mm + preset.pocket_depth_mm
    )
    min_pedestal_top = plate_h + preset.pocket_depth_mm + 2.0
    pedestal_top_z = max(target_pedestal_top, min_pedestal_top)
    pedestal_h = pedestal_top_z - plate_h

    keyhole_y = base_r - 10.5
    side_hole_x = base_r - 8.5

    with BuildPart() as part:
        rim_h = 4.5 if cfg.assembly_mode == "split-parts" else 0.0
        rim_t = 2.4
        Cylinder(
            radius=base_r,
            height=plate_h + rim_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        # Carve interior of retention ring + top (+Y) keyway slot cleanly
        if cfg.assembly_mode == "split-parts":
            with Locations((0.0, 0.0, plate_h)):
                Cylinder(
                    radius=base_r - rim_t,
                    height=rim_h + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((0.0, base_r, plate_h - 0.1)):
                Box(
                    4.4,
                    4.0,
                    rim_h + 0.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
        with Locations((0.0, 0.0, plate_h)):
            Cylinder(
                radius=pedestal_outer_r,
                height=pedestal_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
        pocket_z = pedestal_top_z - preset.pocket_depth_mm
        with Locations((0.0, 0.0, pocket_z)):
            Cylinder(
                radius=preset.pocket_diameter_mm / 2.0,
                height=preset.pocket_depth_mm + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, 0.0, 0.0)):
            Cylinder(
                radius=2.1,
                height=pocket_z + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        slot_len = base_r + 2.0
        with Locations((0.0, -slot_len / 2.0, -0.1)):
            Box(
                4.8,
                slot_len,
                2.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        if keyhole_y > pedestal_outer_r + 6.5:
            with Locations((0.0, keyhole_y - 1.4, -0.1)):
                Cylinder(
                    radius=3.5,
                    height=plate_h + 0.4,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((0.0, keyhole_y + 1.0, -0.1)):
                Box(
                    4.0,
                    4.8,
                    plate_h + 0.4,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            with Locations((0.0, keyhole_y + 0.5, -0.1)):
                Box(
                    7.4,
                    6.2,
                    2.3,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
        if side_hole_x > pedestal_outer_r + 5.5:
            for sx in (-side_hole_x, side_hole_x):
                with Locations((sx, 0.0, -0.1)):
                    Cylinder(
                        radius=2.2,
                        height=plate_h + 0.4,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )
                with Locations((sx, 0.0, plate_h - 2.0)):
                    Cylinder(
                        radius=4.0,
                        height=2.2,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_round_base.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
    return mesh


def build_led_base(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build the precision LED base resting flat at Z = 0 using build123d.

    Includes:
      - Flange plate extending 3.5 mm beyond the outer shade wall
      - Seating groove (in split-parts mode) with clearance_mm radial tolerance
      - Central LED pedestal positioned so the emitter sits at (0, 0, led_z_mm)
      - Recessed LED pocket matching the selected hardware preset
      - Rear (-Y) cable routing slot keeping the +Y projection hemisphere unobstructed
    """
    if cfg.lamp_type == "wall_mount":
        return build_wall_mount_base(cfg)
    if cfg.lamp_type == "wall_box":
        return build_wall_box_base(cfg)
    if cfg.lamp_type == "wall_round":
        return build_wall_round_base(cfg)
    preset = get_led_preset(cfg.led_preset)
    base_h = cfg.base_plate_height_mm
    groove_depth = cfg.shade_groove_depth_mm
    flange_r = cfg.outer_radius_mm + 3.5

    pedestal_outer_r = preset.pocket_diameter_mm / 2.0 + 2.0
    target_pedestal_top = (
        cfg.led_z_mm - preset.emitter_offset_from_bottom_mm + preset.pocket_depth_mm
    )
    min_pedestal_top = base_h + preset.pocket_depth_mm + 2.0
    pedestal_top_z = max(target_pedestal_top, min_pedestal_top)
    pedestal_h = pedestal_top_z - base_h

    with BuildPart() as part:
        # 1. Base flange plate
        if cfg.lamp_type == "cylinder":
            Cylinder(
                radius=flange_r,
                height=base_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
        else:
            Box(
                2.0 * flange_r,
                2.0 * flange_r,
                base_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )

        # 2. Central LED pedestal
        with Locations((0.0, 0.0, base_h)):
            Cylinder(
                radius=pedestal_outer_r,
                height=pedestal_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )

        # 3. Recessed LED pocket at top of pedestal
        pocket_z = pedestal_top_z - preset.pocket_depth_mm
        with Locations((0.0, 0.0, pocket_z)):
            Cylinder(
                radius=preset.pocket_diameter_mm / 2.0,
                height=preset.pocket_depth_mm + 1.0,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 4. Seating groove for removable shade (omitted in single-body fused mode)
        if cfg.assembly_mode == "split-parts":
            groove_z = base_h - groove_depth
            g_in = cfg.inner_radius_mm - cfg.clearance_mm
            g_out = cfg.outer_radius_mm + cfg.clearance_mm
            if cfg.lamp_type == "cylinder":
                with Locations((0.0, 0.0, groove_z)):
                    Cylinder(
                        radius=g_out,
                        height=groove_depth + 0.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )
                    Cylinder(
                        radius=g_in,
                        height=groove_depth + 0.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.ADD,
                    )
            else:
                with Locations((0.0, 0.0, groove_z)):
                    Box(
                        2.0 * g_out,
                        2.0 * g_out,
                        groove_depth + 0.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )
                    Box(
                        2.0 * g_in,
                        2.0 * g_in,
                        groove_depth + 0.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.ADD,
                    )

        # 5. Rear (-Y) USB cable channel carved partially into top of flange (bottom stays solid)
        slot_len = flange_r + 2.0
        slot_z = max(1.6, base_h - 1.2)
        slot_h = 3.2
        with Locations((0.0, -slot_len / 2.0, slot_z)):
            Box(
                5.0,
                slot_len,
                slot_h,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "base.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    # Guarantee flat seating at Z = 0.0
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
    return mesh
