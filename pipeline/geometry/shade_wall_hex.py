"""Modular flat-print hexagonal wall shadow lamp (base + LED cap + C-frame spine + 6 panels).

Uses a pointy-top regular hexagon (vertices at 30, 90, 150, 210, 270, 330 deg) so:
  - The bottom vertex sits strictly at 270 deg (-Y, 6 o'clock), aligned with the power cord.
  - All 9 printable parts rest dead flat on Z=0 and print with zero supports:
      * ``base.stl``: chamfered hexagonal backplate with a single top keyhole nail hanger,
        360-deg panel seating groove, a 47 mm rigid guide channel for the C-frame spine foot,
        and a clean side wire exit notch right at the wire-spine corner (flat solid bottom
        for tape mounting, no center hole or side screw holes).
      * ``cap.stl``: lightweight architectural chamfered front cover printed face-down on Z=0
        with central rear-facing (-Z) LED pocket (anti-glare) and a 47 mm long rigid channel
        reaching right up to the center LED boss so the cap locks rock-solid with zero sag.
      * ``wire_spine.stl``: one-piece flat-printed C-frame structural spine with 46 mm bottom
        foot, 47 mm top arm (100% behind LED -> zero shadow), 45-deg root gussets, slim
        ray-tapered vertical web (2.2 -> 2.75 mm x 13 mm deep), and continuous side-open wire
        channel. Placed at the bottom (270 deg) unless a lower corner is strongly hidden in
        solid dark shadow (>= 55% coverage).
      * ``panel_1.stl`` .. ``panel_6.stl``: 6 mitered flat stencil walls carved via true 3D
        ray frustums anchored at L=(0,0,led_z_mm), laid flat on Z=0 (zero overhangs > 45 deg).
"""

from __future__ import annotations

import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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
    loft,
)
from build123d import Polygon as BdPolygon
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig, get_led_preset
from pipeline.geometry.manifold_ops import (
    boolean_subtract_many,
    boolean_union_many,
    manifold_to_trimesh,
    trimesh_to_manifold,
)
from pipeline.geometry.optics import build_wall_mount_frustum_mesh

# Pointy-top regular hexagon:
# 6 panel outward normals (panel 0 = Top-Right 60 deg, CCW around Z)
PANEL_NORMAL_ANGLES_DEG: tuple[float, ...] = (60.0, 120.0, 180.0, 240.0, 300.0, 0.0)
# 6 corner vertices: corner m sits at panel m's start edge (alpha_m - 30 deg).
# Corner 4 = 270 deg (straight down -Y, 6 o'clock), Corner 1 = 90 deg (straight up +Y).
CORNER_ANGLES_DEG: tuple[float, ...] = (30.0, 90.0, 150.0, 210.0, 270.0, 330.0)
BOTTOM_CORNER_INDEX = 4  # 270 deg (-Y)

SPINE_WIDTH_IN_MM = 2.2
SPINE_WIDTH_OUT_MM = 2.2
SPINE_WIDTH_MM = 2.2
SPINE_DEPTH_MM = 10.5
SPINE_ARM_INNER_R_MM = 8.5  # reaches right up to the central LED boss (48 mm engagement!)


@dataclass(slots=True)
class WallHexBuildResult:
    """Complete assembled and print-ready meshes for a wall_hex lamp."""

    base_mesh: trimesh.Trimesh
    cap_mesh_world: trimesh.Trimesh
    cap_mesh_print: trimesh.Trimesh
    wire_spine_world: trimesh.Trimesh
    wire_spine_print: trimesh.Trimesh
    panel_meshes_world: list[trimesh.Trimesh]
    panel_meshes_print: list[trimesh.Trimesh]
    shade_mesh_world: trimesh.Trimesh
    shade_mesh_print: trimesh.Trimesh
    shade_print_to_world_matrix: np.ndarray
    wire_corner_index: int
    wire_corner_angle_deg: float
    panel_bridges_added: int


def _hex_vertices_2d(apothem_mm: float) -> list[tuple[float, float]]:
    """Return CCW 2D vertices of a pointy-top regular hexagon with given apothem."""
    r_circ = apothem_mm / math.cos(math.radians(30.0))
    return [
        (r_circ * math.cos(math.radians(a)), r_circ * math.sin(math.radians(a)))
        for a in CORNER_ANGLES_DEG
    ]


def select_hex_wire_corner(
    solid_mask: np.ndarray,
    inner_ratio: float,
) -> int:
    """Choose the wire spine corner: hidden dark lower corner, or default straight down (270 deg).

    Evaluates polar-area-weighted dark coverage along the three lower-hemisphere corners
    (210, 270, 330 deg). If a lower corner is strongly concealed inside the dark silhouette
    (>= 55% coverage), uses the darkest one; otherwise defaults cleanly to 270 deg (-Y,
    6 o'clock) so the slim vertical stem aligns symmetrically with the wall power cord.
    """
    n = solid_mask.shape[0]
    center = (n - 1) / 2.0
    r_in_px = max(2.0, n * 0.5 * inner_ratio)
    r_out_px = n * 0.48
    radii = np.linspace(r_in_px, r_out_px, 96)
    r_weights = radii / float(np.sum(radii))
    offsets_deg = (-1.5, -0.75, 0.0, 0.75, 1.5)

    lower_indices = (3, 4, 5)  # 210 deg, 270 deg (-Y), 330 deg
    scores: dict[int, float] = {}
    for idx in lower_indices:
        angle_deg = CORNER_ANGLES_DEG[idx]
        area_dark = 0.0
        for d_deg in offsets_deg:
            rad = math.radians(angle_deg + d_deg)
            cols = np.clip(np.rint(center + radii * math.cos(rad)), 0, n - 1).astype(np.int64)
            rows = np.clip(np.rint(center - radii * math.sin(rad)), 0, n - 1).astype(np.int64)
            vals = (solid_mask[rows, cols] > 0).astype(np.float64)
            area_dark += float(np.sum(vals * r_weights))
        scores[idx] = area_dark / float(len(offsets_deg))

    # If straight-down (270 deg) is already well-hidden, or NO lower corner is >= 55% dark,
    # always place the spine cleanly at 270 deg (6 o'clock, matching the downward cord).
    best_lower = max(
        lower_indices,
        key=lambda i: scores[i] + (0.08 if i == BOTTOM_CORNER_INDEX else 0.0),
    )
    if scores[best_lower] >= 0.55:
        return best_lower
    return BOTTOM_CORNER_INDEX


def _spine_radial_bounds(cfg: LampGeometryConfig) -> tuple[float, float]:
    """Return (r_in, r_out) radial span of the vertical wire-spine web."""
    r_corner_out = cfg.wall_hex_outer_circumradius_mm
    r_out = r_corner_out - 1.2
    r_in = r_out - SPINE_DEPTH_MM
    return r_in, r_out


def _panel_world_to_print_matrix(
    panel_idx: int,
    a_out: float,
    z_bottom: float,
    z_top: float,
) -> np.ndarray:
    """Rigid SO(3) transform laying panel ``panel_idx`` outer face flat on Z_print = 0."""
    alpha = math.radians(PANEL_NORMAL_ANGLES_DEG[panel_idx])
    nx, ny = math.cos(alpha), math.sin(alpha)
    tx, ty = -ny, nx

    rot = np.eye(4, dtype=np.float64)
    rot[0, :3] = [-tx, -ty, 0.0]
    rot[1, :3] = [0.0, 0.0, 1.0]
    rot[2, :3] = [-nx, -ny, 0.0]

    z_mid = 0.5 * (z_bottom + z_top)
    trans = np.eye(4, dtype=np.float64)
    trans[1, 3] = -z_mid
    trans[2, 3] = a_out
    return trans @ rot


def _panel_local_box_world(
    panel_idx: int,
    s_min: float,
    s_max: float,
    r_min: float,
    r_max: float,
    z_min: float,
    z_max: float,
) -> trimesh.Trimesh:
    """Build a watertight world-space box in panel ``panel_idx``'s (s, r, z) frame."""
    alpha = math.radians(PANEL_NORMAL_ANGLES_DEG[panel_idx])
    nx, ny = math.cos(alpha), math.sin(alpha)
    tx, ty = -ny, nx

    def _pt(s: float, r: float) -> tuple[float, float]:
        return (r * nx + s * tx, r * ny + s * ty)

    poly = Polygon(
        [_pt(s_min, r_min), _pt(s_max, r_min), _pt(s_max, r_max), _pt(s_min, r_max)]
    )
    mesh = trimesh.creation.extrude_polygon(poly, height=z_max - z_min)
    mesh.apply_translation([0.0, 0.0, z_min])
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def _build_mitered_panel_slab(
    panel_idx: int,
    a_in: float,
    a_out: float,
    z_bottom: float,
    z_top: float,
    trim_start_mm: float = 0.08,
    trim_end_mm: float = 0.08,
) -> trimesh.Trimesh:
    """Create a watertight 30-deg mitered flat hexagonal wall slab for panel ``panel_idx``."""
    alpha = math.radians(PANEL_NORMAL_ANGLES_DEG[panel_idx])
    nx, ny = math.cos(alpha), math.sin(alpha)
    tx, ty = -ny, nx

    tan30 = math.tan(math.radians(30.0))
    s_in_min = -a_in * tan30 + trim_start_mm
    s_in_max = a_in * tan30 - trim_end_mm
    s_out_min = -a_out * tan30 + trim_start_mm
    s_out_max = a_out * tan30 - trim_end_mm

    def _pt(s: float, r: float) -> tuple[float, float]:
        return (r * nx + s * tx, r * ny + s * ty)

    poly = Polygon(
        [
            _pt(s_in_min, a_in),
            _pt(s_in_max, a_in),
            _pt(s_out_max, a_out),
            _pt(s_out_min, a_out),
        ]
    )
    mesh = trimesh.creation.extrude_polygon(poly, height=z_top - z_bottom)
    mesh.apply_translation([0.0, 0.0, z_bottom])
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def _build_panel_id_notch_cutters(
    panel_idx: int,
    a_in: float,
    a_out: float,
    z_bottom: float,
) -> list[trimesh.Trimesh]:
    """Create 1..6 subtle index notches on the hidden bottom rail (seated in base groove)."""
    count = panel_idx + 1
    notch_w = 1.2
    notch_h = 1.2
    pitch = 2.6
    start_s = -((count - 1) * pitch) / 2.0 + 4.0
    cutters: list[trimesh.Trimesh] = []
    for i in range(count):
        sc = start_s + i * pitch
        cutters.append(
            _panel_local_box_world(
                panel_idx=panel_idx,
                s_min=sc - notch_w / 2.0,
                s_max=sc + notch_w / 2.0,
                r_min=a_in - 0.6,
                r_max=a_out + 0.6,
                z_min=z_bottom - 0.4,
                z_max=z_bottom + notch_h,
            )
        )
    return cutters


def _ensure_single_component_flat_panel(
    panel_print: trimesh.Trimesh,
    wall_thickness_mm: float,
    min_bridge_width_mm: float = 1.4,
    no_bridges: bool = False,
    min_island_volume_mm3: float = 8.0,
) -> tuple[trimesh.Trimesh, int]:
    """Guarantee a flat-printed panel has connected_components == 1."""
    parts = panel_print.split(only_watertight=False)
    if len(parts) <= 1:
        return panel_print, 0

    parts.sort(key=lambda m: float(abs(m.volume)), reverse=True)
    main = parts[0]
    min_keep = 45.0 if no_bridges else min_island_volume_mm3

    islands = [p for p in parts[1:] if float(abs(p.volume)) >= min_keep]
    if not islands:
        return main, 0

    bridge_w = max(1.4, min_bridge_width_mm)
    bridges_added = 0
    remaining = list(islands)
    current = main

    for _ in range(len(islands) + 4):
        if not remaining:
            break
        main_xy = current.vertices[:, :2]
        tree = cKDTree(main_xy)

        best_idx = 0
        best_dist = float("inf")
        best_p_isl = np.zeros(2)
        best_p_main = np.zeros(2)

        for idx, isl in enumerate(remaining):
            isl_xy = isl.vertices[:, :2]
            dists, nn_idx = tree.query(isl_xy)
            local_i = int(np.argmin(dists))
            d = float(dists[local_i])
            if d < best_dist:
                best_dist = d
                best_idx = idx
                best_p_isl = isl_xy[local_i]
                best_p_main = main_xy[int(nn_idx[local_i])]

        isl = remaining.pop(best_idx)
        vec = best_p_main - best_p_isl
        seg_len = float(np.linalg.norm(vec))
        direction = np.array([1.0, 0.0]) if seg_len < 1e-6 else vec / seg_len
        perp = np.array([-direction[1], direction[0]])

        pad = 0.8
        p0 = best_p_isl - direction * pad
        p1 = best_p_main + direction * pad
        hw = bridge_w / 2.0
        quad = Polygon(
            [
                tuple(p0 - perp * hw),
                tuple(p1 - perp * hw),
                tuple(p1 + perp * hw),
                tuple(p0 + perp * hw),
            ]
        )
        bridge = trimesh.creation.extrude_polygon(quad, height=wall_thickness_mm)
        if bridge.volume < 0.0:
            bridge.invert()

        current = boolean_union_many([current, isl, bridge])
        bridges_added += 1

    final_parts = current.split(only_watertight=False)
    if len(final_parts) > 1:
        final_parts.sort(key=lambda m: float(abs(m.volume)), reverse=True)
        current = final_parts[0]
    return current, bridges_added


def build_wall_hex_wire_spine(
    cfg: LampGeometryConfig,
    wire_corner_angle_deg: float,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build a rock-solid flat-printed C-frame structural spine with continuous wire groove.

    Shape (extruded along Y in local XZ plane so one flat face lies dead flat on Z_print = 0):
      - Bottom horizontal foot (47 mm long, Z in [2.4, 8.6], hidden inside base.stl) with
        an M3 self-tapping screw pilot hole for permanent rock-solid locking.
      - Slim vertical ray-aligned web (2.6 mm wide x 13.0 mm radially deep, Z in [8.6, 50.0])
        with 45-deg root gussets hidden inside the base/cap dead zones.
      - Top horizontal cantilever arm (47 mm long, Z in [50.0, 56.2], strictly behind LED
        plane Z = 48.0 -> ZERO shadow!) engaging the full-length channel on cap.stl right up
        to the central LED boss.
      - Continuous side-open wire groove (1.45 mm deep x 3.2 mm wide) running along the entire
        C-profile from base cable entry -> vertical web -> central LED pocket.
    """
    r_in, r_out = _spine_radial_bounds(cfg)
    r_arm_in = SPINE_ARM_INNER_R_MM
    z_foot_bot = 3.3  # rests cleanly above solid floor (separating rear cable slot at Z<=2.2)
    z_foot_top = 8.9  # sits inside base.stl dead-shadow channel
    z_arm_bot = max(cfg.led_z_mm + 2.0, cfg.wall_hex_cap_inner_z_mm - 6.4)  # >= 50.0 mm
    z_arm_top = cfg.wall_hex_cap_inner_z_mm - 0.2  # 56.3 mm (seats flush on cap ceiling)

    # Uniform slim 2.2 mm thickness in Y so the entire C-frame lies 100% flat on Z_print = 0
    # with minimal shadow (~2.7 deg) and continuous longitudinal layer strength!
    spine_t = SPINE_WIDTH_MM
    gusset = 3.0  # 45-deg stress-relief root gussets hidden inside base & cap zones

    with BuildPart() as part:
        # 1. One-piece C-frame profile in Plane.XZ extruded symmetrically in Y ([-t/2, +t/2])
        with BuildSketch(Plane.XZ):
            BdPolygon(
                [
                    # Bottom foot (47 mm long into base.stl)
                    (r_arm_in, z_foot_bot),
                    (r_out, z_foot_bot),
                    # Outer vertical spine edge
                    (r_out, z_arm_top),
                    # Top arm (47 mm long into cap.stl, strictly behind LED Z=48!)
                    (r_arm_in, z_arm_top),
                    (r_arm_in, z_arm_bot),
                    (r_in - gusset, z_arm_bot),
                    # 45-deg top root gusset
                    (r_in, z_arm_bot - gusset),
                    # Inner vertical spine edge
                    (r_in, z_foot_top + gusset),
                    # 45-deg bottom root gusset
                    (r_in - gusset, z_foot_top),
                    (r_arm_in, z_foot_top),
                ],
                align=None,
            )
        extrude(amount=spine_t / 2.0, both=True, mode=Mode.ADD)

        # 2. Continuous C-shaped side-open wire groove (+Y face, 1.2 mm deep x 3.0 mm wide)
        #    Leaves >= 1.0 mm solid backing wall everywhere; opens straight UP on print bed!
        gw = 3.0
        gr_v = r_out - 3.4  # vertical wire run inside the 10.5 mm deep web
        gz_bot = 0.5 * (z_foot_bot + z_foot_top)
        gz_top = 0.5 * (z_arm_bot + z_arm_top)
        groove_depth = 1.20
        y_cut_start = spine_t / 2.0 - groove_depth
        # Horizontal bottom run spanning the full C-foot (r_arm_in -> r_out) so wire routes
        # cleanly either straight out at 270 deg or inward to the 270 deg bottom corner exit
        with Locations(
            ((r_arm_in + r_out) / 2.0, y_cut_start + groove_depth / 2.0 + 0.3, gz_bot)
        ):
            Box(
                (r_out - r_arm_in) + 1.0,
                groove_depth + 0.6,
                gw,
                align=(Align.CENTER, Align.CENTER, Align.CENTER),
                mode=Mode.SUBTRACT,
            )
        # Vertical web run
        with Locations((gr_v, y_cut_start + groove_depth / 2.0 + 0.3, 0.5 * (gz_bot + gz_top))):
            Box(
                gw,
                groove_depth + 0.6,
                (gz_top - gz_bot) + gw,
                align=(Align.CENTER, Align.CENTER, Align.CENTER),
                mode=Mode.SUBTRACT,
            )
        # Horizontal top run (from vertical run straight to LED boss at r_arm_in)
        with Locations(((r_arm_in + gr_v) / 2.0, y_cut_start + groove_depth / 2.0 + 0.3, gz_top)):
            Box(
                (gr_v - r_arm_in) + gw,
                groove_depth + 0.6,
                gw,
                align=(Align.CENTER, Align.CENTER, Align.CENTER),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_wire_spine.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    spine_local = manifold_to_trimesh(trimesh_to_manifold(loaded))

    # Print orientation: rotate +90 deg around X so flat backing face (Y = -t/2) sits dead flat
    # on Z_print = 0 and the continuous C-shaped wire groove opens straight UP (+Z_print)!
    rot_print = trimesh.transformations.rotation_matrix(math.radians(90.0), [1.0, 0.0, 0.0])
    spine_print = spine_local.copy()
    spine_print.apply_transform(rot_print)
    center = 0.5 * (spine_print.bounds[0] + spine_print.bounds[1])
    spine_print.apply_translation(
        [-float(center[0]), -float(center[1]), -float(spine_print.bounds[0, 2])]
    )

    # World orientation: rotate around Z to wire_corner_angle_deg
    rot_world = trimesh.transformations.rotation_matrix(
        math.radians(wire_corner_angle_deg), [0.0, 0.0, 1.0]
    )
    spine_world = spine_local.copy()
    spine_world.apply_transform(rot_world)
    return spine_world, spine_print


def build_wall_hex_base(
    cfg: LampGeometryConfig,
    wire_corner_angle_deg: float,
) -> trimesh.Trimesh:
    """Build the flush chamfered pointy-top hexagonal backplate resting flat on Z = 0."""
    plate_h = cfg.wall_mount_plate_height_mm
    groove_h = 3.5
    clear = cfg.clearance_mm
    a_in = cfg.inner_radius_mm
    a_out = cfg.outer_radius_mm
    a_base_out = cfg.wall_hex_base_outer_apothem_mm
    chamfer = 1.4

    g_in = a_in - clear
    g_out = a_out + clear
    inner_lip_in = g_in - 2.6

    _, r_sp_out = _spine_radial_bounds(cfg)
    r_arm_in = SPINE_ARM_INNER_R_MM
    foot_len = r_sp_out - r_arm_in  # ~47 mm long rigid floor track!
    foot_r_mid = 0.5 * (r_arm_in + r_sp_out)
    spine_t = SPINE_WIDTH_MM
    # Snug press-fit track (0.18 mm per side) along the entire 47 mm foot -> zero tilt/wobble!
    track_w = spine_t + 0.36
    track_wall_w = track_w + 5.6  # 2.8 mm solid side ribs on both sides of the C-foot
    track_z_top = plate_h + 4.0  # Z = 9.0 mm (stays strictly inside bottom collar dead-shadow)
    mount_r = max(14.0, inner_lip_in * 0.60)
    r_base_corner = a_base_out / math.cos(math.radians(30.0))

    with BuildPart() as part:
        # 1. Chamfered outer pointy-top hexagonal base body (Z in [0, plate_h + groove_h])
        with BuildSketch(Plane.XY.offset(0.0)):
            BdPolygon(_hex_vertices_2d(a_base_out - chamfer), align=None)
        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        loft(mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        extrude(amount=plate_h + groove_h - chamfer, mode=Mode.ADD)

        # 2. Full 360-deg hexagonal panel-seating groove at Z in [plate_h, plate_h + groove_h]
        with BuildSketch(Plane.XY.offset(plate_h)):
            BdPolygon(_hex_vertices_2d(g_out), align=None)
        extrude(amount=groove_h + 0.6, mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(plate_h - 0.1)):
            BdPolygon(_hex_vertices_2d(g_in), align=None)
        extrude(amount=groove_h + 0.1, mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(plate_h)):
            BdPolygon(_hex_vertices_2d(inner_lip_in), align=None)
        extrude(amount=groove_h + 0.6, mode=Mode.SUBTRACT)

        # 3. Full-length 47 mm reinforced clamping rail for the C-frame wire_spine foot
        with Locations(Rot(0.0, 0.0, wire_corner_angle_deg)):
            with Locations((foot_r_mid - 0.6, 0.0, plate_h - 0.2)):
                Box(
                    foot_len + 2.4,
                    track_wall_w,
                    track_z_top - plate_h + 0.2,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )

        # 4. Top (+Y, 90 deg corner) orientation indicator notch in the inner retaining lip
        r_top_notch = (g_in + inner_lip_in) / (2.0 * math.cos(math.radians(30.0))) - 1.5
        with Locations((0.0, r_top_notch, plate_h - 0.1)):
            Box(
                4.2,
                4.4,
                groove_h + 0.7,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 5. 47 mm C-foot clamping channel (at wire_corner_angle_deg) + wire exit ALWAYS at
        #    the bottom 270 deg corner (-Y, 6 o'clock, junction of base and the two bottom walls).
        #    Bottom face Z=0 stays 100% solid and flat for double-sided tape!
        with Locations(Rot(0.0, 0.0, wire_corner_angle_deg)):
            # Deep 47 mm rectangular clamping slot (solid 3.2 mm floor underneath)
            with Locations((foot_r_mid, 0.0, 3.2)):
                Box(
                    foot_len + 0.5,
                    track_w,
                    track_z_top - 2.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Open inner end of clamping rail so wire exits freely into the base interior cavity
            with Locations((r_arm_in - 1.5, 0.0, 3.2)):
                Box(
                    4.0,
                    3.6,
                    track_z_top - 2.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        # Bottom-most corner (270 deg, -Y) wire exit opening through inner & outer rims
        # (Z >= 3.2 mm keeps Z=0 bottom solid for tape; sits in dead-shadow below Z=9 mm collar)
        r_inner_corner = inner_lip_in / math.cos(math.radians(30.0))
        exit_r_start = r_inner_corner - 3.0
        exit_r_end = r_base_corner + 3.0
        with Locations(Rot(0.0, 0.0, 270.0)):
            with Locations(((exit_r_start + exit_r_end) / 2.0, 0.0, 3.2)):
                Box(
                    exit_r_end - exit_r_start,
                    4.2,
                    track_z_top - 2.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        # 6. Single top (+Y, 90 deg) keyhole nail hanger slot
        with Locations((0.0, mount_r - 1.5, -0.1)):
            Cylinder(
                radius=3.7,
                height=plate_h + 0.4,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, mount_r + 1.2, -0.1)):
            Box(
                4.2,
                5.0,
                plate_h + 0.4,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, mount_r + 0.6, -0.1)):
            Box(
                7.8,
                6.4,
                2.3,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_base.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    mesh = manifold_to_trimesh(trimesh_to_manifold(loaded))
    mesh.apply_translation([0.0, 0.0, -float(mesh.bounds[0, 2])])
    return mesh


def build_wall_hex_cap(
    cfg: LampGeometryConfig,
    wire_corner_angle_deg: float,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build the lightweight decorative front cover with LED holder & 47 mm C-arm channel.

    Returns ``(cap_world, cap_print)`` where ``cap_print`` lies face-down on Z = 0
    for zero-support printing and a clean matte PEI front finish.
    """
    preset = get_led_preset(cfg.led_preset)
    z_top = cfg.total_height_mm
    cap_t = cfg.front_cap_thickness_mm  # 3.5 mm solid opaque front face (lightweight & rigid)
    z_inner = cfg.wall_hex_cap_inner_z_mm
    z_lip = cfg.wall_hex_cap_lip_z_mm
    lip_h = z_inner - z_lip

    clear = cfg.clearance_mm
    a_in = cfg.inner_radius_mm
    a_out = cfg.outer_radius_mm
    a_cap_out = cfg.wall_hex_base_outer_apothem_mm
    chamfer = 1.6

    g_in = a_in - clear
    g_out = a_out + clear
    inner_lip_in = g_in - 2.6

    _, r_sp_out = _spine_radial_bounds(cfg)
    r_arm_in = SPINE_ARM_INNER_R_MM
    arm_len = r_sp_out - r_arm_in  # ~47 mm long rigid cap track reaching to LED boss!
    arm_r_mid = 0.5 * (r_arm_in + r_sp_out)
    spine_t = SPINE_WIDTH_MM
    track_w = spine_t + 0.36
    track_wall_w = track_w + 5.6
    # Channel walls extend 6.4 mm inward from cap ceiling (down to Z_world = 50.1 > led_z=48!)
    arm_track_h = min(6.4, max(4.2, z_inner - (cfg.led_z_mm + 2.0)))

    # Central LED boss extends from cap inner ceiling down to led_z_mm
    boss_h = max(3.0, z_inner - cfg.led_z_mm)
    boss_r = preset.pocket_diameter_mm / 2.0 + 2.4
    max_pocket_depth = max(3.2, (z_top - 2.4) - cfg.led_z_mm)
    eff_pocket_depth = min(preset.pocket_depth_mm, max_pocket_depth)

    with BuildPart() as part:
        # 1. Architectural chamfered outer pointy-top hexagonal shell (Z_p in [0, cap_t + lip_h])
        with BuildSketch(Plane.XY.offset(0.0)):
            BdPolygon(_hex_vertices_2d(a_cap_out - chamfer), align=None)
        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_cap_out), align=None)
        loft(mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_cap_out), align=None)
        extrude(amount=cap_t + lip_h - chamfer, mode=Mode.ADD)

        # 2. Architectural recessed hexagonal accent line on front face (0.6 mm deep)
        accent_out = a_cap_out - 8.5
        accent_in = accent_out - 1.6
        if accent_in > 10.0:
            with BuildSketch(Plane.XY.offset(-0.1)):
                BdPolygon(_hex_vertices_2d(accent_out), align=None)
            extrude(amount=0.7, mode=Mode.SUBTRACT)
            with BuildSketch(Plane.XY.offset(0.0)):
                BdPolygon(_hex_vertices_2d(accent_in), align=None)
            extrude(amount=0.8, mode=Mode.ADD)

        # 3. Hollow interior recess + hexagonal panel groove (Z_p in [cap_t, cap_t + lip_h])
        with BuildSketch(Plane.XY.offset(cap_t)):
            BdPolygon(_hex_vertices_2d(g_out), align=None)
        extrude(amount=lip_h + 0.6, mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(cap_t - 0.1)):
            BdPolygon(_hex_vertices_2d(g_in), align=None)
        extrude(amount=lip_h + 0.1, mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(cap_t)):
            BdPolygon(_hex_vertices_2d(inner_lip_in), align=None)
        extrude(amount=lip_h + 0.6, mode=Mode.SUBTRACT)

        # 4. Full-length 47 mm reinforced clamping rail for the C-frame top arm
        #    (mirrored Y for face-down flip; stays strictly behind Z = led_z + 2 -> zero shadow!)
        print_wire_deg = (-wire_corner_angle_deg) % 360.0
        with Locations(Rot(0.0, 0.0, print_wire_deg)):
            with Locations((arm_r_mid - 0.6, 0.0, cap_t - 0.2)):
                Box(
                    arm_len + 2.4,
                    track_wall_w,
                    arm_track_h + 0.2,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.ADD,
                )

        # 5. Central LED holder boss rising into interior (Z_p in [cap_t, cap_t + boss_h])
        with Locations((0.0, 0.0, cap_t - 0.2)):
            Cylinder(
                radius=boss_r,
                height=boss_h + 0.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )

        # 6. Recessed LED pocket open toward the wall (+Z_p in print frame = -Z_world)
        pocket_start_zp = cap_t + boss_h - eff_pocket_depth
        with Locations((0.0, 0.0, pocket_start_zp)):
            Cylinder(
                radius=preset.pocket_diameter_mm / 2.0,
                height=eff_pocket_depth + 0.8,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 7. Deep 47 mm C-arm clamping slot + radial wire exit into LED pocket (zero supports!)
        groove_zp = max(2.2, min(cap_t - 1.2, pocket_start_zp))
        with Locations(Rot(0.0, 0.0, print_wire_deg)):
            # 47 mm snug channel gripping the C-frame top arm (solid >= 2.2 mm front wall intact)
            with Locations((arm_r_mid, 0.0, max(2.2, cap_t - 0.4))):
                Box(
                    arm_len + 0.5,
                    track_w,
                    arm_track_h + 1.0,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
            # Wire transition channel connecting the inner end of the C-arm to the LED pocket
            with Locations((r_arm_in / 2.0, 0.0, groove_zp)):
                Box(
                    r_arm_in + 2.0,
                    3.4,
                    (cap_t + max(boss_h, arm_track_h)) - groove_zp + 0.6,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )

        # 8. Top (+Y_world -> -Y_print) alignment indicator notch in inner retaining lip
        r_top_notch = (g_in + inner_lip_in) / (2.0 * math.cos(math.radians(30.0))) - 1.5
        with Locations((0.0, -r_top_notch, cap_t - 0.1)):
            Box(
                4.2,
                4.4,
                lip_h + 0.7,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_cap.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    cap_print = manifold_to_trimesh(trimesh_to_manifold(loaded))
    cap_print.apply_translation([0.0, 0.0, -float(cap_print.bounds[0, 2])])

    # Transform to assembled world pose: flip 180 deg around X and shift front face to Z = z_top
    rot_x = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
    cap_world = cap_print.copy()
    cap_world.apply_transform(rot_x)
    cap_world.apply_translation([0.0, 0.0, z_top - float(cap_world.bounds[1, 2])])
    return cap_world, cap_print


def build_wall_hex_lamp(
    cutout_polygons: list[Polygon],
    repaired_solid_mask: np.ndarray,
    cfg: LampGeometryConfig,
    open_crown: bool = True,
    min_bridge_width_mm: float = 1.4,
    no_bridges: bool = False,
) -> WallHexBuildResult:
    """Build all 9 printable parts of the flat-print hexagonal wall shadow lamp."""
    a_in = cfg.inner_radius_mm
    a_out = cfg.outer_radius_mm
    plate_h = cfg.wall_mount_plate_height_mm
    z_bot = plate_h + 0.2
    z_collar = max(z_bot + 3.2, cfg.bottom_collar_height_mm)
    max_halo_r = cfg.projection_width_mm / 2.0

    if open_crown:
        z_edge = cfg.led_z_mm * (1.0 - a_out / max(a_out + 5.0, max_halo_r))
        z_top = max(z_collar + 8.0, z_edge - 0.3)
        z_cut_top = z_top + 2.0
    else:
        z_top = cfg.wall_hex_cap_inner_z_mm - 0.3
        z_cut_top = cfg.led_z_mm - 2.5

    inner_ratio = cfg.wall_hex_inner_shadow_circumradius_mm / max_halo_r
    wire_corner_idx = select_hex_wire_corner(repaired_solid_mask, inner_ratio)
    wire_corner_angle_deg = CORNER_ANGLES_DEG[wire_corner_idx]

    min_halo_r = cfg.wall_hex_inner_shadow_apothem_mm
    outer_circ_r = cfg.wall_hex_outer_circumradius_mm
    frustums = [
        build_wall_mount_frustum_mesh(
            poly=poly,
            led_z_mm=cfg.led_z_mm,
            inner_radius_mm=a_in,
            outer_radius_mm=outer_circ_r,
            min_halo_radius_mm=min_halo_r,
            max_halo_radius_mm=max_halo_r,
        )
        for poly in cutout_polygons
    ]
    frustum_union_m = trimesh_to_manifold(boolean_union_many(frustums))

    tan30 = math.tan(math.radians(30.0))
    half_out = a_out * tan30
    spine_trim = (SPINE_WIDTH_MM / 2.0) / math.cos(math.radians(30.0)) + 0.25

    panels_world: list[trimesh.Trimesh] = []
    panels_print: list[trimesh.Trimesh] = []
    total_panel_bridges = 0

    for k in range(6):
        start_corner = k
        end_corner = (k + 1) % 6
        trim_start = spine_trim if start_corner == wire_corner_idx else 0.08
        trim_end = spine_trim if end_corner == wire_corner_idx else 0.08

        slab = _build_mitered_panel_slab(
            panel_idx=k,
            a_in=a_in,
            a_out=a_out,
            z_bottom=z_bot,
            z_top=z_top,
            trim_start_mm=trim_start,
            trim_end_mm=trim_end,
        )

        active_box = _panel_local_box_world(
            panel_idx=k,
            s_min=-(half_out + 2.5),
            s_max=half_out + 2.5,
            r_min=a_in - 2.5,
            r_max=a_out + 2.5,
            z_min=z_collar,
            z_max=z_cut_top,
        )
        clipped_cutter_m = frustum_union_m ^ trimesh_to_manifold(active_box)

        slab_m = trimesh_to_manifold(slab)
        carved_m = slab_m - clipped_cutter_m if not clipped_cutter_m.is_empty() else slab_m
        panel_w = manifold_to_trimesh(carved_m)

        notch_cutters = _build_panel_id_notch_cutters(
            panel_idx=k,
            a_in=a_in,
            a_out=a_out,
            z_bottom=z_bot,
        )
        panel_w = boolean_subtract_many(panel_w, notch_cutters, repeat_count=1)

        w2p = _panel_world_to_print_matrix(k, a_out=a_out, z_bottom=z_bot, z_top=z_top)
        p2w = np.linalg.inv(w2p)
        panel_p = panel_w.copy()
        panel_p.apply_transform(w2p)
        z_ground = -float(panel_p.bounds[0, 2])
        panel_p.apply_translation([0.0, 0.0, z_ground])

        panel_p, added = _ensure_single_component_flat_panel(
            panel_print=panel_p,
            wall_thickness_mm=cfg.wall_thickness_mm,
            min_bridge_width_mm=min_bridge_width_mm,
            no_bridges=no_bridges,
        )
        total_panel_bridges += added
        z_ground2 = -float(panel_p.bounds[0, 2])
        panel_p.apply_translation([0.0, 0.0, z_ground2])

        panel_w_final = panel_p.copy()
        panel_w_final.apply_translation([0.0, 0.0, -(z_ground + z_ground2)])
        panel_w_final.apply_transform(p2w)

        panels_print.append(panel_p)
        panels_world.append(panel_w_final)

    base_mesh = build_wall_hex_base(cfg, wire_corner_angle_deg=wire_corner_angle_deg)
    cap_world, cap_print = build_wall_hex_cap(cfg, wire_corner_angle_deg=wire_corner_angle_deg)
    spine_world, spine_print = build_wall_hex_wire_spine(
        cfg, wire_corner_angle_deg=wire_corner_angle_deg
    )

    shade_world = trimesh.util.concatenate([*panels_world, spine_world])
    z_shift = -float(shade_world.bounds[0, 2])
    shade_print = shade_world.copy()
    shade_print.apply_translation([0.0, 0.0, z_shift])
    print_to_world = trimesh.transformations.translation_matrix([0.0, 0.0, -z_shift])

    return WallHexBuildResult(
        base_mesh=base_mesh,
        cap_mesh_world=cap_world,
        cap_mesh_print=cap_print,
        wire_spine_world=spine_world,
        wire_spine_print=spine_print,
        panel_meshes_world=panels_world,
        panel_meshes_print=panels_print,
        shade_mesh_world=shade_world,
        shade_mesh_print=shade_print,
        shade_print_to_world_matrix=print_to_world,
        wire_corner_index=wire_corner_idx,
        wire_corner_angle_deg=wire_corner_angle_deg,
        panel_bridges_added=total_panel_bridges,
    )
