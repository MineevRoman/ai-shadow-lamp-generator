"""Parametric LED base enclosure built with build123d."""

from __future__ import annotations

import math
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


def _wall_round_arm_dims(cfg: LampGeometryConfig) -> dict[str, float]:
    """Shared dimensions for the symmetric flat-sided removable C-arm and centered base socket.

    The entire arm, tenon, and LED head share ONE uniform thickness ``arm_w`` centered at
    ``X = 0`` (no offset, no protruding block), so it prints 100% flat on the bed with
    smooth parallel sides, longitudinal layer lines, and zero supports.
    """
    preset = get_led_preset(cfg.led_preset)
    plate_h = cfg.wall_mount_plate_height_mm
    clear = cfg.clearance_mm
    base_r = cfg.inner_radius_mm - clear
    seat_r = cfg.outer_radius_mm
    rim_t = 2.4

    arm_w = preset.pocket_diameter_mm + 2.8  # uniform upper X thickness (1.4 mm side walls)
    tenon_w = 4.6  # narrower X width at base (less shadow!)
    tenon_d = 9.0  # wider Y depth toward base center (much stiffer cantilever!)
    socket_floor_z = max(1.8, plate_h - 3.0)  # solid floor stays under the deep socket
    boss_top_z = plate_h + 7.5  # deep clamping socket (10.5 mm deep for plate_h=5.0)

    post_y_out = base_r - rim_t
    post_y_in = post_y_out - tenon_d

    cap_r = arm_w / 2.0
    cap_h = preset.pocket_depth_mm + 2.8  # blind top wall >= 2.8 mm blocks reverse glare
    cap_z0 = max(plate_h + 14.0, cfg.led_z_mm - 1.5)
    cap_z1 = cap_z0 + cap_h

    return {
        "plate_h": plate_h,
        "clear": clear,
        "base_r": base_r,
        "seat_r": seat_r,
        "rim_t": rim_t,
        "arm_w": arm_w,
        "arm_x_center": 0.0,
        "tenon_w": tenon_w,
        "tenon_d": tenon_d,
        "socket_floor_z": socket_floor_z,
        "boss_top_z": boss_top_z,
        "post_y_out": post_y_out,
        "post_y_in": post_y_in,
        "cap_r": cap_r,
        "cap_h": cap_h,
        "cap_z0": cap_z0,
        "cap_z1": cap_z1,
        "pocket_d": preset.pocket_diameter_mm,
        "pocket_depth": preset.pocket_depth_mm,
    }


def _uses_removable_wall_round_arm(cfg: LampGeometryConfig) -> bool:
    preset = get_led_preset(cfg.led_preset)
    clear = cfg.clearance_mm if cfg.assembly_mode == "split-parts" else -0.4
    base_r = cfg.inner_radius_mm - clear
    rim_t = 2.4
    return (
        cfg.assembly_mode == "split-parts"
        and preset.pocket_diameter_mm <= 10.0
        and (base_r - rim_t) >= 18.0
    )


def build_wall_round_led_arm(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build a symmetric, uniform flat-sided removable C-arm lying flat on Z = 0.

    Features:
      - ONE uniform thickness ``arm_w`` centered at ``X = 0`` (no offset, no step)
      - Slim outer edge (``y_back``) for minimal shadow + wide inner buttress sloping
        toward the center of the base for maximum stiffness
      - Blind rear-facing (-Z) circular LED pocket inside the head (solid 2.8 mm closed top)
      - Deep, continuous, clearly visible wire groove (3.0 x 2.8 mm) running from the LED
        pocket straight down the inner/center-facing edge to the base tenon
    """
    d = _wall_round_arm_dims(cfg)
    arm_w = d["arm_w"]
    tenon_w = d["tenon_w"]
    post_y_out = d["post_y_out"]
    post_y_in = d["post_y_in"]
    socket_floor_z = d["socket_floor_z"]
    boss_top_z = d["boss_top_z"]
    cap_r = d["cap_r"]
    cap_h = d["cap_h"]
    cap_z0 = d["cap_z0"]
    cap_z1 = d["cap_z1"]
    pocket_r = d["pocket_d"] / 2.0
    pocket_depth = d["pocket_depth"]

    y_back = -post_y_out
    y_front = -post_y_in
    shoulder_y = y_front + 1.2
    knee_z = max(boss_top_z + 2.0, cap_z0 - 8.5)

    with BuildPart() as arm:
        # 1. Rotated plug tenon: narrow in X (4.6 mm, less shadow), wide in Y (9.0 mm, stiff!)
        with BuildSketch(Plane.YZ):
            BdPolygon(
                [
                    (y_back + 0.5, socket_floor_z),
                    (y_front - 0.5, socket_floor_z),
                    (y_front, socket_floor_z + 0.6),
                    (y_front, boss_top_z + 0.4),
                    (y_back, boss_top_z + 0.4),
                    (y_back, socket_floor_z + 0.6),
                ],
                align=None,
            )
        extrude(amount=tenon_w / 2.0, both=True, mode=Mode.ADD)

        # 2. Upper arm & LED head (uniform arm_w, rests on boss top above the narrow tenon)
        with BuildSketch(Plane.YZ):
            BdPolygon(
                [
                    (y_back, boss_top_z),
                    (shoulder_y, boss_top_z),
                    (shoulder_y, boss_top_z + 1.8),
                    (-cap_r, cap_z0),
                    (cap_r, cap_z0),
                    (cap_r, cap_z1),
                    (-cap_r, cap_z1),
                    (y_back, knee_z + 4.0),
                ],
                align=None,
            )
        extrude(amount=arm_w / 2.0, both=True, mode=Mode.ADD)

        # 3. Blind (NON-through) rear-facing (-Z) circular LED pocket inside the head
        with Locations((0.0, 0.0, cap_z0 - 0.2)):
            Cylinder(
                radius=pocket_r,
                height=pocket_depth + 0.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 4. Deep, clearly visible wire groove (3.0 x 2.8 mm) along the inner face
        groove_w = 3.0
        groove_d = 2.8
        with Locations((0.0, -(cap_r + pocket_r) / 2.0, cap_z0 - 0.3)):
            Box(
                groove_w,
                cap_r - pocket_r + 2.8,
                min(cap_h - 2.2, pocket_depth),
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with BuildSketch(Plane.YZ):
            BdPolygon(
                [
                    (shoulder_y - groove_d, boss_top_z + 1.0),
                    (shoulder_y + 2.0, boss_top_z + 1.0),
                    (-cap_r + 2.0, cap_z0 + 1.2),
                    (-cap_r - groove_d + 0.8, cap_z0 + 1.2),
                ],
                align=None,
            )
        extrude(amount=groove_w / 2.0, both=True, mode=Mode.SUBTRACT)

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_round_led_arm.stl"
        export_stl(arm.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    # Rotate -90° around Y so the smooth flat side lies dead flat on the print bed (Z = 0)
    rot = trimesh.transformations.rotation_matrix(math.radians(-90.0), [0.0, 1.0, 0.0])
    mesh.apply_transform(rot)
    center = 0.5 * (mesh.bounds[0] + mesh.bounds[1])
    mesh.apply_translation([-float(center[0]), -float(center[1]), -float(mesh.bounds[0, 2])])
    return mesh


def build_wall_round_base(cfg: LampGeometryConfig) -> trimesh.Trimesh:
    """Build a flush internal round backplate with a full 360-deg seating shoulder.

    The bottom plate matches ``outer_radius_mm`` so the shade ring rests flat around the
    entire 360-deg circumference on ``Z = plate_h``, centered by a raised inner lip.
    Only one clean wire channel + through-hole sits at ``-Y`` (6 o'clock); no USB-C
    port and no wall-mounting screw/keyhole cutouts are added.

    For compact point LEDs (``pocket_diameter_mm <= 10 mm``, e.g. ``smd_point_1mm`` and
    ``point_led_5mm``) in ``split-parts`` mode, builds a reinforced socket boss fused to
    the centering rim at ``-Y`` that accepts the removable flat-printed C-arm
    (``build_wall_round_led_arm``) with ``clearance_mm`` slip-fit tolerance. The wire
    through-hole is placed clear of the socket walls so it never weakens the mount root.
    Larger puck LEDs keep the classic central forward pedestal.
    """
    preset = get_led_preset(cfg.led_preset)
    plate_h = cfg.wall_mount_plate_height_mm
    clear = cfg.clearance_mm if cfg.assembly_mode == "split-parts" else -0.4
    base_r = cfg.inner_radius_mm - clear
    seat_r = cfg.outer_radius_mm if cfg.assembly_mode == "split-parts" else base_r
    rim_h = 4.5 if cfg.assembly_mode == "split-parts" else 0.0
    rim_t = 2.4

    use_removable_arm = _uses_removable_wall_round_arm(cfg)

    pedestal_outer_r = preset.pocket_diameter_mm / 2.0 + 2.0
    target_pedestal_top = (
        cfg.led_z_mm - preset.emitter_offset_from_bottom_mm + preset.pocket_depth_mm
    )
    min_pedestal_top = plate_h + preset.pocket_depth_mm + 2.0
    pedestal_top_z = max(target_pedestal_top, min_pedestal_top)
    pedestal_h = pedestal_top_z - plate_h

    with BuildPart() as part:
        # 1. Full 360-deg flat seating baseplate matching shade outer_radius_mm
        Cylinder(
            radius=seat_r,
            height=plate_h,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
        # 2. Raised inner centering lip (rim) so shade slides over and rests flush on Z=plate_h
        if cfg.assembly_mode == "split-parts":
            with Locations((0.0, 0.0, plate_h - 0.1)):
                Cylinder(
                    radius=base_r,
                    height=rim_h + 0.1,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )
            with Locations((0.0, 0.0, plate_h)):
                Cylinder(
                    radius=base_r - rim_t,
                    height=rim_h + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Clean full-depth top (+Y) keyway notch ONLY in the centering lip
            with Locations((0.0, base_r - rim_t / 2.0, plate_h - 0.05)):
                Box(
                    4.4,
                    rim_t + 3.0,
                    rim_h + 0.55,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        if use_removable_arm:
            d = _wall_round_arm_dims(cfg)
            socket_w = d["tenon_w"] + 2.0 * d["clear"]
            socket_d = d["tenon_d"] + 2.0 * d["clear"]
            socket_x_center = d["arm_x_center"]
            socket_y_center = -(d["post_y_out"] + d["post_y_in"]) / 2.0
            boss_w = socket_w + 5.6  # >= 2.8 mm solid side walls
            boss_d = socket_d + 3.6
            boss_y_back = -d["post_y_out"] - 1.2  # overlaps/fuses directly into rim
            boss_y_center = boss_y_back + boss_d / 2.0

            # Reinforced socket boss fused into both backplate and centering rim
            with Locations((socket_x_center, boss_y_center, plate_h - 0.2)):
                Box(
                    boss_w,
                    boss_d,
                    d["boss_top_z"] - plate_h + 0.2,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )

            # Rectangular plug socket with solid floor (never pierces baseplate bottom)
            with Locations((socket_x_center, socket_y_center, d["socket_floor_z"])):
                Box(
                    socket_w,
                    socket_d,
                    d["boss_top_z"] - d["socket_floor_z"] + 0.5,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

            # Clear vertical wire through-hole placed IN FRONT of the boss (never cuts socket walls)
            wire_hole_y = boss_y_back + boss_d + 2.2
            with Locations((0.0, wire_hole_y, -0.1)):
                Box(
                    3.2,
                    3.2,
                    plate_h + 0.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Single rear cable groove (-Y) from outer edge straight to the wire through-hole
            slot_end_y = wire_hole_y + 1.4
            slot_start_y = -seat_r - 1.0
            slot_len = slot_end_y - slot_start_y
            with Locations((0.0, (slot_start_y + slot_end_y) / 2.0, -0.1)):
                Box(
                    4.0,
                    slot_len,
                    2.7,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
        else:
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
            # Central vertical wire through-hole down to rear cable channel
            with Locations((0.0, 0.0, -0.1)):
                Cylinder(
                    radius=2.2,
                    height=pocket_z + 1.1,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Single rear cable groove (-Y) from outer edge straight to center hole
            slot_len = seat_r + 2.0
            with Locations((0.0, -slot_len / 2.0, -0.1)):
                Box(
                    4.0,
                    slot_len,
                    2.7,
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
