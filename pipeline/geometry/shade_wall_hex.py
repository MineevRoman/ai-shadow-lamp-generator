"""Modular flat-print hexagonal wall shadow lamp (base w/ central LED post + optional cap).

Uses a pointy-top regular hexagon (vertices at 30, 90, 150, 210, 270, 330 deg) so:
  - The bottom vertex sits strictly at 270 deg (-Y, 6 o'clock), aligned with the power cord.
  - All printable parts rest dead flat on Z=0 and print with zero supports:
      * ``base.stl``: chamfered hexagonal backplate with a single top keyhole nail hanger,
        360-deg panel seating groove, an integrated central hollow vertical LED post with a
        stepped top spigot + 5mm LED seat, and a clean internal wire channel exiting at the
        bottom 270-deg corner (flat solid bottom for double-sided tape).
      * ``led_collar.stl``: slim locking ring that slides down over a clear LED sleeve onto
        the central post spigot to clamp the bulb securely at L=(0, 0, led_z_mm).
      * ``cap.stl`` (optional, when ``include_cap=True``): lightweight architectural chamfered
        front cover printed face-down on Z=0 with a 360-deg panel-locking groove.
      * ``panel_1.stl`` .. ``panel_6.stl``: 6 identical-width mitered flat stencil walls carved
        via true 3D ray frustums anchored at L=(0, 0, led_z_mm), laid flat on Z=0 (zero
        overhangs > 45 deg, zero corner wire-spine shadow gap).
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
    Circle,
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

from pipeline.config import LampGeometryConfig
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

# Central hollow LED post dimensions (casts zero shadow outside inner dead-zone hexagon)
LED_POST_ROOT_RADIUS_MM = 8.0
LED_POST_SHAFT_RADIUS_MM = 4.2   # 8.4 mm OD main column (rigid up to 60+ mm height)
LED_POST_SPIGOT_RADIUS_MM = 3.4  # 6.8 mm OD top spigot for clear sleeve + collar ring
LED_POST_SPIGOT_HEIGHT_MM = 4.0
LED_POST_BORE_RADIUS_MM = 2.0    # 4.0 mm ID wire passage (>= 1.4 mm wall everywhere)
LED_POST_BULB_SEAT_RADIUS_MM = 2.65  # 5.3 mm direct seat for 5mm dome LED
LED_POST_BULB_SEAT_DEPTH_MM = 2.2
LED_POST_TOP_CLEARANCE_MM = 6.0  # post ends 6.0 mm below optical emitter center L
LED_COLLAR_INNER_RADIUS_MM = 3.8  # 7.6 mm ID slides over sleeve onto 6.8 mm spigot
LED_COLLAR_OUTER_RADIUS_MM = 5.4  # 10.8 mm OD (1.6 mm wall >= 1.2 mm DFM minimum)
LED_COLLAR_HEIGHT_MM = 3.6
LED_GLARE_CAP_RADIUS_MM = 8.5    # 17.0 mm OD round glare-shield disc above LED
LED_GLARE_CAP_DISC_H_MM = 2.0    # solid opaque front disc (chamfered)
LED_GLARE_CAP_SOCKET_ID_R_MM = 3.9  # 7.8 mm ID press-fit onto clear LED tube
LED_GLARE_CAP_SOCKET_OD_R_MM = 5.5  # 11.0 mm OD (1.6 mm wall)
LED_GLARE_CAP_SOCKET_H_MM = 3.2
HEX_GROOVE_FLOOR_Z_MM = 2.0      # recessed groove floor (keeps 2.0 mm solid tape-ready base)
HEX_GROOVE_DEPTH_MM = 3.2        # 3.2 mm deep panel grip with rim top at Z=5.2 mm!
# Rear 3xAAA battery compartment (horizontal 54.5 x 38.5 x 14.2 mm pocket, zero supports)
BATTERY_3AAA_POCKET_W_MM = 54.5
BATTERY_3AAA_POCKET_H_MM = 38.5
BATTERY_3AAA_POCKET_DEPTH_MM = 14.2
BATTERY_3AAA_POCKET_Y_OFFSET_MM = -2.0
BATTERY_3AAA_COVER_W_MM = 59.0
BATTERY_3AAA_COVER_H_MM = 43.0
BATTERY_3AAA_COVER_T_MM = 2.4
BATTERY_3AAA_SWITCH_W_MM = 10.5
BATTERY_3AAA_SWITCH_H_MM = 5.5


@dataclass(slots=True)
class WallHexBuildResult:
    """Complete assembled and print-ready meshes for a wall_hex lamp."""

    base_mesh: trimesh.Trimesh
    base_mesh_world: trimesh.Trimesh
    cap_mesh_world: trimesh.Trimesh | None
    cap_mesh_print: trimesh.Trimesh | None
    led_collar_print: trimesh.Trimesh
    led_glare_cap_print: trimesh.Trimesh
    battery_box_world: trimesh.Trimesh | None
    battery_box_print: trimesh.Trimesh | None
    battery_cover_print: trimesh.Trimesh | None
    wire_spine_world: trimesh.Trimesh | None
    wire_spine_print: trimesh.Trimesh | None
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


def build_wall_hex_led_collar() -> trimesh.Trimesh:
    """Build the slim flat-printed retention ring that locks the LED sleeve onto the post."""
    with BuildPart() as part:
        with Locations((0.0, 0.0, 0.0)):
            Cylinder(
                radius=LED_COLLAR_OUTER_RADIUS_MM,
                height=LED_COLLAR_HEIGHT_MM,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )
            Cylinder(
                radius=LED_COLLAR_INNER_RADIUS_MM,
                height=LED_COLLAR_HEIGHT_MM + 0.6,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_led_collar.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    collar = manifold_to_trimesh(trimesh_to_manifold(loaded))
    collar.apply_translation([0.0, 0.0, -float(collar.bounds[0, 2])])
    return collar


def build_wall_hex_led_glare_cap() -> trimesh.Trimesh:
    """Build a sleek round glare-shield cap (Z > led_z -> zero wall shadow) printed face-down."""
    chamfer = 0.6
    disc_h = LED_GLARE_CAP_DISC_H_MM
    sock_h = LED_GLARE_CAP_SOCKET_H_MM
    r_disc = LED_GLARE_CAP_RADIUS_MM

    with BuildPart() as part:
        # Chamfered round front face resting flat on Z=0
        with BuildSketch(Plane.XY.offset(0.0)):
            Circle(radius=r_disc - chamfer)
        with BuildSketch(Plane.XY.offset(chamfer)):
            Circle(radius=r_disc)
        loft(mode=Mode.ADD)

        with Locations((0.0, 0.0, chamfer - 0.05)):
            Cylinder(
                radius=r_disc,
                height=(disc_h - chamfer) + 0.05,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )

        # Rear press-fit socket that slips onto the top of the transparent LED tube
        with Locations((0.0, 0.0, disc_h - 0.2)):
            Cylinder(
                radius=LED_GLARE_CAP_SOCKET_OD_R_MM,
                height=sock_h + 0.2,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )
        with Locations((0.0, 0.0, disc_h)):
            Cylinder(
                radius=LED_GLARE_CAP_SOCKET_ID_R_MM,
                height=sock_h + 0.6,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_led_glare_cap.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    cap = manifold_to_trimesh(trimesh_to_manifold(loaded))
    cap.apply_translation([0.0, 0.0, -float(cap.bounds[0, 2])])
    return cap


def build_wall_hex_battery_box(
    cfg: LampGeometryConfig,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build zero-support rear 3xAAA battery housing (printed upside-down on Z=0).

    Returns ``(box_world, box_print)`` where ``box_world`` sits in Z in [0, 16.5] flush
    against the wall, with a horizontal 54.5 x 38.5 x 14.2 mm pocket for a standard 3xAAA
    holder, a 2.4 mm flush rear cover rabbet, a bottom 270-deg slide-switch slot, a top
    90-deg keyhole nail hanger, and a central 6 mm wire pass-through to the LED post.
    """
    box_h = cfg.wall_hex_battery_box_height_mm  # 16.5 mm
    a_base_out = cfg.wall_hex_base_outer_apothem_mm
    chamfer = 1.0
    deck_t = box_h - BATTERY_3AAA_POCKET_DEPTH_MM  # 2.3 mm solid top deck (lies on Z_print=0)
    r_base_corner = a_base_out / math.cos(math.radians(30.0))

    # Flip Y for upside-down print orientation (180 deg around X -> Y_print = -Y_world)
    pocket_y_p = -BATTERY_3AAA_POCKET_Y_OFFSET_MM  # +2.0 mm in print frame
    # Top (+Y_world -> -Y_print) keyhole hanger sits cleanly above the battery pocket
    keyhole_y_p = -(BATTERY_3AAA_COVER_H_MM / 2.0 - BATTERY_3AAA_POCKET_Y_OFFSET_MM + 6.5)

    with BuildPart() as part:
        # 1. Outer chamfered pointy-top hex body (Z_p in [0, box_h])
        with BuildSketch(Plane.XY.offset(0.0)):
            BdPolygon(_hex_vertices_2d(a_base_out - chamfer), align=None)
        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        loft(mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        extrude(amount=box_h - chamfer, mode=Mode.ADD)

        # 2. Main 3xAAA battery pocket opening straight UP (+Z_p = rear wall face)
        with Locations((0.0, pocket_y_p, deck_t)):
            Box(
                BATTERY_3AAA_POCKET_W_MM,
                BATTERY_3AAA_POCKET_H_MM,
                BATTERY_3AAA_POCKET_DEPTH_MM + 0.6,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 3. Flush rear rabbet step for battery_cover.stl (Z_p in [box_h - 2.5, box_h])
        with Locations((0.0, pocket_y_p, box_h - BATTERY_3AAA_COVER_T_MM - 0.1)):
            Box(
                BATTERY_3AAA_COVER_W_MM + 0.4,
                BATTERY_3AAA_COVER_H_MM + 0.4,
                BATTERY_3AAA_COVER_T_MM + 0.7,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 4. Central 6 mm wire pass-through hole through the solid top deck into base.stl
        with Locations((0.0, 0.0, -0.1)):
            Cylinder(
                radius=3.0,
                height=deck_t + 0.8,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 5. Bottom (270 deg world -> +Y_print = 90 deg) mini slide-switch slot
        sw_z = deck_t + 3.0
        with Locations((0.0, r_base_corner - 6.0, sw_z)):
            Box(
                BATTERY_3AAA_SWITCH_W_MM,
                16.0,
                BATTERY_3AAA_SWITCH_H_MM,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 6. Top (+Y_world -> -Y_print) keyhole nail hanger in rear wall (Z_p near box_h)
        with Locations((0.0, keyhole_y_p + 1.5, box_h - 6.0)):
            Cylinder(
                radius=3.6,
                height=6.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, keyhole_y_p - 1.2, box_h - 6.0)):
            Box(
                4.2,
                5.0,
                6.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, keyhole_y_p - 0.6, box_h - 4.5)):
            Box(
                7.6,
                6.2,
                2.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_battery_box.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    box_print = manifold_to_trimesh(trimesh_to_manifold(loaded))
    box_print.apply_translation([0.0, 0.0, -float(box_print.bounds[0, 2])])

    # World pose: flip 180 deg around X so rear cover face sits flush on wall Z = 0
    rot_x = trimesh.transformations.rotation_matrix(math.pi, [1.0, 0.0, 0.0])
    box_world = box_print.copy()
    box_world.apply_transform(rot_x)
    box_world.apply_translation([0.0, 0.0, -float(box_world.bounds[0, 2])])
    return box_world, box_print


def build_wall_hex_battery_cover() -> trimesh.Trimesh:
    """Build flush flat-printed rear lid for the 3xAAA battery compartment."""
    w = BATTERY_3AAA_COVER_W_MM - 0.2  # 58.8 mm (0.3 mm per side clearance in 59.4 mm rabbet)
    h = BATTERY_3AAA_COVER_H_MM - 0.2  # 42.8 mm
    t = BATTERY_3AAA_COVER_T_MM        # 2.4 mm

    with BuildPart() as part:
        with Locations((0.0, 0.0, 0.0)):
            Box(w, h, t, align=(Align.CENTER, Align.CENTER, Align.MIN), mode=Mode.ADD)
        # Small finger-nail pry notch at bottom edge (-Y)
        with Locations((0.0, -h / 2.0, -0.1)):
            Cylinder(
                radius=3.2,
                height=t + 0.4,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wall_hex_battery_cover.stl"
        export_stl(part.part, str(stl_path), tolerance=0.05, angular_tolerance=0.1)
        loaded = trimesh.load_mesh(stl_path, file_type="stl")

    cover = manifold_to_trimesh(trimesh_to_manifold(loaded))
    cover.apply_translation([0.0, 0.0, -float(cover.bounds[0, 2])])
    return cover


def build_wall_hex_base(
    cfg: LampGeometryConfig,
    wire_corner_angle_deg: float = 270.0,
) -> trimesh.Trimesh:
    """Build low-profile chamfered pointy-top hex backplate with integrated central LED post."""
    del wire_corner_angle_deg  # wire always exits cleanly at bottom 270 deg (-Y) corner
    groove_floor_z = HEX_GROOVE_FLOOR_Z_MM  # 2.0 mm solid floor under panel groove
    groove_h = HEX_GROOVE_DEPTH_MM          # 3.2 mm deep panel grip -> rim top at Z=5.2 mm!
    rim_top_z = groove_floor_z + groove_h   # 5.2 mm (< 5.5 mm bottom collar -> minimal dead zone)
    plate_h = min(4.2, rim_top_z - 0.8)     # 4.2 mm solid center deck for keyhole hanger
    clear = cfg.clearance_mm
    a_in = cfg.inner_radius_mm
    a_out = cfg.outer_radius_mm
    a_base_out = cfg.wall_hex_base_outer_apothem_mm
    chamfer = 1.0

    g_in = a_in - clear
    g_out = a_out + clear
    inner_lip_in = g_in - 2.2

    mount_r = max(14.5, min(inner_lip_in - 8.5, inner_lip_in * 0.62))
    r_base_corner = a_base_out / math.cos(math.radians(30.0))

    # Central hollow LED post rising from base center to 6.0 mm below optical emitter L
    # (relative to base bottom Z_world = wall_hex_battery_box_height_mm)
    box_z_off = cfg.wall_hex_battery_box_height_mm
    local_led_z = cfg.led_z_mm - box_z_off
    z_post_top = max(plate_h + 12.0, local_led_z - LED_POST_TOP_CLEARANCE_MM)
    z_spigot_bot = z_post_top - LED_POST_SPIGOT_HEIGHT_MM
    z_root_top = min(z_spigot_bot - 2.0, plate_h + 5.0)

    with BuildPart() as part:
        # 1. Low-profile chamfered pointy-top hex base body (Z in [0, rim_top_z=5.2 mm])
        with BuildSketch(Plane.XY.offset(0.0)):
            BdPolygon(_hex_vertices_2d(a_base_out - chamfer), align=None)
        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        loft(mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(chamfer)):
            BdPolygon(_hex_vertices_2d(a_base_out), align=None)
        extrude(amount=rim_top_z - chamfer, mode=Mode.ADD)

        # 2. Recessed 360-deg hexagonal panel-seating groove at Z in [2.0, 5.2] (3.2 mm deep!)
        with BuildSketch(Plane.XY.offset(groove_floor_z)):
            BdPolygon(_hex_vertices_2d(g_out), align=None)
        extrude(amount=groove_h + 0.6, mode=Mode.SUBTRACT)

        with BuildSketch(Plane.XY.offset(groove_floor_z - 0.1)):
            BdPolygon(_hex_vertices_2d(g_in), align=None)
        extrude(amount=groove_h + 0.1, mode=Mode.ADD)

        with BuildSketch(Plane.XY.offset(plate_h)):
            BdPolygon(_hex_vertices_2d(inner_lip_in), align=None)
        extrude(amount=(rim_top_z - plate_h) + 0.6, mode=Mode.SUBTRACT)

        # 3. Integrated central vertical LED post (conical root + 8.0 mm shaft + 6.8 mm spigot)
        with BuildSketch(Plane.XY.offset(plate_h - 0.5)):
            Circle(radius=LED_POST_ROOT_RADIUS_MM)
        with BuildSketch(Plane.XY.offset(z_root_top)):
            Circle(radius=LED_POST_SHAFT_RADIUS_MM)
        loft(mode=Mode.ADD)

        with Locations((0.0, 0.0, z_root_top - 0.5)):
            Cylinder(
                radius=LED_POST_SHAFT_RADIUS_MM,
                height=(z_spigot_bot - z_root_top) + 0.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )

        with Locations((0.0, 0.0, z_spigot_bot - 0.5)):
            Cylinder(
                radius=LED_POST_SPIGOT_RADIUS_MM,
                height=LED_POST_SPIGOT_HEIGHT_MM + 0.5,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.ADD,
            )

        # 4. Central vertical wire bore (all the way down to rear wall channel Z=0) + 5mm LED seat
        with Locations((0.0, 0.0, -0.1)):
            Cylinder(
                radius=LED_POST_BORE_RADIUS_MM,
                height=z_post_top + 1.1,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
        with Locations((0.0, 0.0, z_post_top - LED_POST_BULB_SEAT_DEPTH_MM)):
            Cylinder(
                radius=LED_POST_BULB_SEAT_RADIUS_MM,
                height=LED_POST_BULB_SEAT_DEPTH_MM + 0.6,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 5. Hidden rear wall-side wire channel (wired mode only; in battery_3aaa mode wires
        #    drop straight down the central bore into battery_box.stl underneath).
        if cfg.power_mode == "wired":
            exit_r_end = r_base_corner + 3.0
            with Locations(Rot(0.0, 0.0, 270.0)):
                with Locations((exit_r_end / 2.0, 0.0, -0.1)):
                    Box(
                        exit_r_end + 1.0,
                        3.6,
                        2.5,
                        align=(Align.CENTER, Align.CENTER, Align.MIN),
                        mode=Mode.SUBTRACT,
                    )

        # 6. Top (+Y, 90 deg corner) orientation indicator notch in the inner retaining lip
        r_top_notch = (g_in + inner_lip_in) / (2.0 * math.cos(math.radians(30.0))) - 1.2
        with Locations((0.0, r_top_notch, plate_h - 0.1)):
            Box(
                4.0,
                4.0,
                (rim_top_z - plate_h) + 0.7,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )

        # 7. Single top (+Y, 90 deg) keyhole nail hanger slot (wired mode; in battery_3aaa
        #    mode the keyhole sits on the rear of battery_box.stl instead).
        if cfg.power_mode == "wired":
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
                    2.0,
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
    wire_corner_angle_deg: float = 270.0,
) -> tuple[trimesh.Trimesh, trimesh.Trimesh]:
    """Build the clean lightweight decorative front cover with 360-deg panel-locking groove.

    Returns ``(cap_world, cap_print)`` where ``cap_print`` lies face-down on Z = 0
    for zero-support printing and a clean matte PEI front finish.
    """
    del wire_corner_angle_deg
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

        # 4. Top (+Y_world -> -Y_print) alignment indicator notch in inner retaining lip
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
    """Build all printable parts of the flat-print hexagonal wall shadow lamp."""
    del repaired_solid_mask  # central LED post eliminates outer wire-spine selection
    a_in = cfg.inner_radius_mm
    a_out = cfg.outer_radius_mm
    box_z_off = cfg.wall_hex_battery_box_height_mm
    z_bot = box_z_off + HEX_GROOVE_FLOOR_Z_MM + 0.2
    z_collar = max(z_bot + 3.2, cfg.bottom_collar_height_mm)
    max_halo_r = cfg.projection_width_mm / 2.0

    if open_crown:
        z_edge = cfg.led_z_mm * (1.0 - a_out / max(a_out + 5.0, max_halo_r))
        z_top = max(z_collar + 8.0, z_edge - 0.3)
        z_cut_top = z_top + 2.0
    else:
        z_top = cfg.wall_hex_cap_inner_z_mm - 0.3
        z_cut_top = cfg.led_z_mm - 2.5

    wire_corner_idx = BOTTOM_CORNER_INDEX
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

    panels_world: list[trimesh.Trimesh] = []
    panels_print: list[trimesh.Trimesh] = []
    total_panel_bridges = 0

    for k in range(6):
        slab = _build_mitered_panel_slab(
            panel_idx=k,
            a_in=a_in,
            a_out=a_out,
            z_bottom=z_bot,
            z_top=z_top,
            trim_start_mm=0.08,
            trim_end_mm=0.08,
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
    base_mesh_world = base_mesh.copy()
    if box_z_off > 0.0:
        base_mesh_world.apply_translation([0.0, 0.0, box_z_off])
    led_collar_print = build_wall_hex_led_collar()
    led_glare_cap_print = build_wall_hex_led_glare_cap()
    if cfg.power_mode == "battery_3aaa":
        battery_box_world, battery_box_print = build_wall_hex_battery_box(cfg)
        battery_cover_print = build_wall_hex_battery_cover()
    else:
        battery_box_world, battery_box_print, battery_cover_print = None, None, None
    if cfg.include_cap:
        cap_world, cap_print = build_wall_hex_cap(cfg, wire_corner_angle_deg=wire_corner_angle_deg)
    else:
        cap_world, cap_print = None, None

    shade_world = trimesh.util.concatenate(panels_world)
    z_shift = -float(shade_world.bounds[0, 2])
    shade_print = shade_world.copy()
    shade_print.apply_translation([0.0, 0.0, z_shift])
    print_to_world = trimesh.transformations.translation_matrix([0.0, 0.0, -z_shift])

    return WallHexBuildResult(
        base_mesh=base_mesh,
        base_mesh_world=base_mesh_world,
        cap_mesh_world=cap_world,
        cap_mesh_print=cap_print,
        led_collar_print=led_collar_print,
        led_glare_cap_print=led_glare_cap_print,
        battery_box_world=battery_box_world,
        battery_box_print=battery_box_print,
        battery_cover_print=battery_cover_print,
        wire_spine_world=None,
        wire_spine_print=None,
        panel_meshes_world=panels_world,
        panel_meshes_print=panels_print,
        shade_mesh_world=shade_world,
        shade_mesh_print=shade_print,
        shade_print_to_world_matrix=print_to_world,
        wire_corner_index=wire_corner_idx,
        wire_corner_angle_deg=wire_corner_angle_deg,
        panel_bridges_added=total_panel_bridges,
    )
