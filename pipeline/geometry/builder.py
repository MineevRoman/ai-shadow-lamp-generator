"""End-to-end orchestration from image file to verified 3D lamp meshes."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import Polygon

from pipeline.config import PipelineConfig
from pipeline.geometry.enclosure import build_led_base
from pipeline.geometry.manifold_ops import boolean_union_many
from pipeline.geometry.shade_cylinder import build_cylinder_shade
from pipeline.geometry.shade_panels import build_box_shade
from pipeline.geometry.shade_wall_box import build_wall_box_shade, build_wall_round_shade
from pipeline.geometry.shade_wall_hex import build_wall_hex_lamp
from pipeline.geometry.shade_wall_mount import build_wall_mount_shade
from pipeline.silhouette.connectivity import ConnectivityResult, repair_connectivity
from pipeline.silhouette.segmenter import SegmentationResult, extract_silhouette
from pipeline.silhouette.vectorizer import vectorize_cutouts


@dataclass(slots=True)
class BuildArtifacts:
    """Intermediate masks, polygons, and generated meshes for one lamp build."""

    config: PipelineConfig
    segmentation: SegmentationResult
    connectivity: ConnectivityResult
    cutout_polygons: list[Polygon]
    shade_mesh_world: trimesh.Trimesh
    shade_mesh_print: trimesh.Trimesh
    shade_z_offset_mm: float
    shade_print_to_world_matrix: np.ndarray
    base_mesh: trimesh.Trimesh
    fused_mesh: trimesh.Trimesh | None
    base_mesh_world: trimesh.Trimesh | None = None
    cap_mesh_world: trimesh.Trimesh | None = None
    cap_mesh_print: trimesh.Trimesh | None = None
    led_collar_print: trimesh.Trimesh | None = None
    led_glare_cap_print: trimesh.Trimesh | None = None
    battery_box_world: trimesh.Trimesh | None = None
    battery_box_print: trimesh.Trimesh | None = None
    battery_cover_print: trimesh.Trimesh | None = None
    wire_spine_world: trimesh.Trimesh | None = None
    wire_spine_print: trimesh.Trimesh | None = None
    panel_meshes_world: list[trimesh.Trimesh] = field(default_factory=list)
    panel_meshes_print: list[trimesh.Trimesh] = field(default_factory=list)
    extra_metadata: dict[str, object] = field(default_factory=dict)


def build_lamp(image_path: Path | str, cfg: PipelineConfig | None = None) -> BuildArtifacts:
    """Execute silhouette extraction, topology repair, ray-frustum carving, and base CAD."""
    config = PipelineConfig() if cfg is None else cfg
    sil_cfg = config.silhouette
    geo_cfg = config.geometry

    open_crown = (
        geo_cfg.lamp_type in ("wall_box", "wall_round", "wall_hex")
        and sil_cfg.polarity == "dark_shadow"
    )

    if geo_cfg.lamp_type == "wall_hex":
        inner_hole_ratio = geo_cfg.wall_hex_inner_shadow_circumradius_mm / (
            geo_cfg.projection_width_mm / 2.0
        )
        seg = extract_silhouette(
            image_path,
            sil_cfg,
            inner_hole_ratio=inner_hole_ratio,
            open_crown=open_crown,
        )
    elif geo_cfg.lamp_type == "wall_box":
        half_proj = geo_cfg.projection_width_mm / 2.0
        inner_rect_ratio = (
            geo_cfg.wall_box_inner_shadow_half_x_mm / half_proj,
            geo_cfg.wall_box_inner_shadow_half_y_mm / half_proj,
        )
        seg = extract_silhouette(
            image_path,
            sil_cfg,
            inner_rect_ratio=inner_rect_ratio,
            open_crown=open_crown,
        )
    elif geo_cfg.lamp_type == "wall_round":
        inner_hole_ratio = geo_cfg.wall_mount_inner_halo_radius_mm / (
            geo_cfg.projection_width_mm / 2.0
        )
        seg = extract_silhouette(
            image_path,
            sil_cfg,
            inner_hole_ratio=inner_hole_ratio,
            open_crown=open_crown,
        )
    elif geo_cfg.lamp_type == "wall_mount":
        mapping_mode = geo_cfg.resolved_wall_sector_mapping
        inner_r_mm = (
            geo_cfg.wall_mount_inner_halo_radius_mm
            if mapping_mode == "canvas"
            else geo_cfg.wall_mount_safe_inner_radius_mm
        )
        inner_hole_ratio = inner_r_mm / (geo_cfg.projection_width_mm / 2.0)
        seg = extract_silhouette(
            image_path,
            sil_cfg,
            inner_hole_ratio=inner_hole_ratio,
            sector_angle_deg=geo_cfg.wall_sector_angle_deg,
            sector_center_deg=geo_cfg.wall_sector_center_deg,
            sector_mapping=mapping_mode,
        )
    else:
        seg = extract_silhouette(image_path, sil_cfg)

    # Physical millimeter scale per canvas pixel measured on the outer lamp wall.
    wall_window_width_mm = geo_cfg.projection_width_mm * geo_cfg.wall_window_scale
    wall_px_mm = wall_window_width_mm / sil_cfg.canvas_resolution

    conn = repair_connectivity(
        solid_mask_in=seg.solid_mask,
        wall_px_mm=wall_px_mm,
        min_bridge_width_mm=sil_cfg.min_bridge_width_mm,
        min_feature_area_mm2=sil_cfg.min_feature_area_mm2,
        no_bridges=sil_cfg.no_bridges,
        seam_stitch_px=sil_cfg.seam_stitch_px,
        open_crown=open_crown,
        radial_thicken_mm=sil_cfg.radial_thicken_mm,
    )

    simplify_wall_mm = sil_cfg.simplify_tolerance_mm / geo_cfg.wall_window_scale
    polygons = vectorize_cutouts(
        cutout_mask=conn.cutout_mask,
        proj_width_mm=geo_cfg.projection_width_mm,
        proj_height_mm=geo_cfg.effective_projection_height_mm,
        simplify_tolerance_wall_mm=simplify_wall_mm,
    )
    if not polygons:
        raise ValueError("Vectorization produced zero cutout polygons")

    base_world: trimesh.Trimesh | None = None
    cap_world: trimesh.Trimesh | None = None
    cap_print: trimesh.Trimesh | None = None
    led_collar_print: trimesh.Trimesh | None = None
    led_glare_cap_print: trimesh.Trimesh | None = None
    battery_box_world: trimesh.Trimesh | None = None
    battery_box_print: trimesh.Trimesh | None = None
    battery_cover_print: trimesh.Trimesh | None = None
    spine_world: trimesh.Trimesh | None = None
    spine_print: trimesh.Trimesh | None = None
    panels_world: list[trimesh.Trimesh] = []
    panels_print: list[trimesh.Trimesh] = []
    extra_meta: dict[str, object] = {}

    if geo_cfg.lamp_type == "wall_hex":
        hex_res = build_wall_hex_lamp(
            cutout_polygons=polygons,
            repaired_solid_mask=conn.solid_mask,
            cfg=geo_cfg,
            open_crown=open_crown,
            min_bridge_width_mm=sil_cfg.min_bridge_width_mm,
            no_bridges=sil_cfg.no_bridges,
        )
        base_mesh = hex_res.base_mesh
        base_world = hex_res.base_mesh_world
        cap_world = hex_res.cap_mesh_world
        cap_print = hex_res.cap_mesh_print
        led_collar_print = hex_res.led_collar_print
        led_glare_cap_print = hex_res.led_glare_cap_print
        battery_box_world = hex_res.battery_box_world
        battery_box_print = hex_res.battery_box_print
        battery_cover_print = hex_res.battery_cover_print
        spine_world = hex_res.wire_spine_world
        spine_print = hex_res.wire_spine_print
        panels_world = hex_res.panel_meshes_world
        panels_print = hex_res.panel_meshes_print
        shade_world = hex_res.shade_mesh_world
        shade_print = hex_res.shade_mesh_print
        shade_z_offset = float(shade_world.bounds[0, 2])
        print_to_world = hex_res.shade_print_to_world_matrix
        extra_meta = {
            "wire_corner_index": hex_res.wire_corner_index,
            "wire_corner_angle_deg": hex_res.wire_corner_angle_deg,
            "panel_bridges_added": hex_res.panel_bridges_added,
            "include_cap": geo_cfg.include_cap,
            "power_mode": geo_cfg.power_mode,
            "led_mount": "central_post",
        }
        fused_mesh = None
    else:
        if geo_cfg.lamp_type == "cylinder":
            shade_world = build_cylinder_shade(polygons, geo_cfg)
            shade_z_offset = float(shade_world.bounds[0, 2])
            shade_print = shade_world.copy()
            shade_print.apply_translation([0.0, 0.0, -shade_z_offset])
            print_to_world = trimesh.transformations.translation_matrix([0.0, 0.0, shade_z_offset])
        elif geo_cfg.lamp_type == "box":
            shade_world = build_box_shade(polygons, geo_cfg)
            shade_z_offset = float(shade_world.bounds[0, 2])
            shade_print = shade_world.copy()
            shade_print.apply_translation([0.0, 0.0, -shade_z_offset])
            print_to_world = trimesh.transformations.translation_matrix([0.0, 0.0, shade_z_offset])
        elif geo_cfg.lamp_type == "wall_box":
            shade_world, shade_print, print_to_world = build_wall_box_shade(
                polygons, geo_cfg, open_crown=open_crown
            )
            shade_z_offset = float(shade_world.bounds[0, 2])
        elif geo_cfg.lamp_type == "wall_round":
            shade_world, shade_print, print_to_world = build_wall_round_shade(
                polygons, geo_cfg, open_crown=open_crown
            )
            shade_z_offset = float(shade_world.bounds[0, 2])
        else:
            shade_world, shade_print, print_to_world = build_wall_mount_shade(polygons, geo_cfg)
            shade_z_offset = float(shade_world.bounds[0, 2])

        base_mesh = build_led_base(geo_cfg)

        fused_mesh = None
        if geo_cfg.assembly_mode == "single-body":
            fused_mesh = boolean_union_many([base_mesh, shade_world])
            fused_mesh.apply_translation([0.0, 0.0, -float(fused_mesh.bounds[0, 2])])

    return BuildArtifacts(
        config=config,
        segmentation=seg,
        connectivity=conn,
        cutout_polygons=polygons,
        shade_mesh_world=shade_world,
        shade_mesh_print=shade_print,
        shade_z_offset_mm=shade_z_offset,
        shade_print_to_world_matrix=print_to_world,
        base_mesh=base_mesh,
        fused_mesh=fused_mesh,
        base_mesh_world=base_world,
        cap_mesh_world=cap_world,
        cap_mesh_print=cap_print,
        led_collar_print=led_collar_print,
        led_glare_cap_print=led_glare_cap_print,
        battery_box_world=battery_box_world,
        battery_box_print=battery_box_print,
        battery_cover_print=battery_cover_print,
        wire_spine_world=spine_world,
        wire_spine_print=spine_print,
        panel_meshes_world=panels_world,
        panel_meshes_print=panels_print,
        extra_metadata=extra_meta,
    )
