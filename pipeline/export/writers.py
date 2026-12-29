"""Strict STL/3MF/SVG/PNG artifact writers and SHA-256 run reporting."""

from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from shapely.geometry import Polygon

from pipeline.config import OUTPUTS_DIR, get_led_preset
from pipeline.geometry.builder import BuildArtifacts
from pipeline.geometry.optics import compute_penumbra_mm
from pipeline.validation.mesh_checks import validate_mesh
from pipeline.validation.shadow_sim import (
    render_soft_shadow_preview,
    simulate_wall_shadow,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _write_bridged_mask_png(
    solid_mask: np.ndarray,
    bridges_mask: np.ndarray,
    out_path: Path,
) -> None:
    """Save visual mask preview: solid=dark slate, cutouts=warm white, bridges=orange."""
    rgb = np.zeros((*solid_mask.shape, 3), dtype=np.uint8)
    rgb[solid_mask == 1] = (28, 34, 44)
    rgb[solid_mask == 0] = (245, 240, 228)
    rgb[bridges_mask == 1] = (255, 107, 53)
    Image.fromarray(rgb, mode="RGB").save(out_path)


def _write_unfolded_svg(
    polygons: list[Polygon],
    proj_width_mm: float,
    out_path: Path,
) -> None:
    """Write 2D projection-wall cutout polygons as a clean vector SVG."""
    half = proj_width_mm / 2.0
    svg = ET.Element(
        "svg",
        {
            "xmlns": "http://www.w3.org/2000/svg",
            "viewBox": f"{-half:.3f} {-half:.3f} {proj_width_mm:.3f} {proj_width_mm:.3f}",
            "width": f"{proj_width_mm:.1f}mm",
            "height": f"{proj_width_mm:.1f}mm",
        },
    )
    ET.SubElement(
        svg,
        "rect",
        {
            "x": f"{-half:.3f}",
            "y": f"{-half:.3f}",
            "width": f"{proj_width_mm:.3f}",
            "height": f"{proj_width_mm:.3f}",
            "fill": "#1c222c",
        },
    )

    def _ring_d(coords: list[tuple[float, float]]) -> str:
        pts = [f"{x:.3f},{y:.3f}" for x, y in coords[:-1]]
        return f"M {' L '.join(pts)} Z"

    for poly in polygons:
        parts = [_ring_d(list(poly.exterior.coords))]
        for interior in poly.interiors:
            parts.append(_ring_d(list(interior.coords)))
        ET.SubElement(
            svg,
            "path",
            {
                "d": " ".join(parts),
                "fill": "#f5f0e4",
                "fill-rule": "evenodd",
            },
        )

    tree = ET.ElementTree(svg)
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


def export_run(
    artifacts: BuildArtifacts,
    run_id: str | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
) -> tuple[Path, dict[str, object]]:
    """Validate geometry strictly, write STL/3MF/SVG/PNG outputs, and verify round-trip IoU."""
    cfg = artifacts.config
    geo = cfg.geometry
    sil = cfg.silhouette
    preset = get_led_preset(geo.led_preset)

    resolved_id = run_id or datetime.now(tz=UTC).strftime("%Y%m%d-%H%M%S")
    run_dir = outputs_dir / resolved_id
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict pre-export mesh validation
    base_check = validate_mesh(artifacts.base_mesh, name="base", strict=True)
    mesh_reports: dict[str, dict[str, object]] = {
        "base": base_check.to_dict(),
    }

    is_wall_hex = geo.lamp_type == "wall_hex" and len(artifacts.panel_meshes_print) == 6
    if is_wall_hex:
        if artifacts.cap_mesh_print is not None:
            cap_check = validate_mesh(artifacts.cap_mesh_print, name="cap", strict=True)
            mesh_reports["cap"] = cap_check.to_dict()
        if artifacts.led_collar_print is not None:
            collar_check = validate_mesh(
                artifacts.led_collar_print, name="led_collar", strict=True
            )
            mesh_reports["led_collar"] = collar_check.to_dict()
        if artifacts.led_glare_cap_print is not None:
            gcap_check = validate_mesh(
                artifacts.led_glare_cap_print, name="led_glare_cap", strict=True
            )
            mesh_reports["led_glare_cap"] = gcap_check.to_dict()
        if artifacts.battery_box_print is not None:
            bbox_check = validate_mesh(
                artifacts.battery_box_print, name="battery_box", strict=True
            )
            mesh_reports["battery_box"] = bbox_check.to_dict()
        if artifacts.battery_cover_print is not None:
            bcov_check = validate_mesh(
                artifacts.battery_cover_print, name="battery_cover", strict=True
            )
            mesh_reports["battery_cover"] = bcov_check.to_dict()
        if artifacts.wire_spine_print is not None:
            spine_check = validate_mesh(
                artifacts.wire_spine_print, name="wire_spine", strict=True
            )
            mesh_reports["wire_spine"] = spine_check.to_dict()
        for idx, panel_mesh in enumerate(artifacts.panel_meshes_print, start=1):
            p_check = validate_mesh(panel_mesh, name=f"panel_{idx}", strict=True)
            mesh_reports[f"panel_{idx}"] = p_check.to_dict()
    else:
        shade_check = validate_mesh(artifacts.shade_mesh_print, name="shade", strict=True)
        mesh_reports["shade"] = shade_check.to_dict()

    # 2. Export binary STL files
    shade_stl = run_dir / "shade.stl"
    base_stl = run_dir / "base.stl"
    artifacts.shade_mesh_print.export(shade_stl, file_type="stl")
    artifacts.base_mesh.export(base_stl, file_type="stl")

    exported_files: dict[str, str] = {
        "shade_stl": "shade.stl",
        "base_stl": "base.stl",
    }

    if is_wall_hex:
        if artifacts.cap_mesh_print is not None:
            cap_stl = run_dir / "cap.stl"
            artifacts.cap_mesh_print.export(cap_stl, file_type="stl")
            exported_files["cap_stl"] = "cap.stl"
        if artifacts.led_collar_print is not None:
            collar_stl = run_dir / "led_collar.stl"
            artifacts.led_collar_print.export(collar_stl, file_type="stl")
            exported_files["led_collar_stl"] = "led_collar.stl"
        if artifacts.led_glare_cap_print is not None:
            gcap_stl = run_dir / "led_glare_cap.stl"
            artifacts.led_glare_cap_print.export(gcap_stl, file_type="stl")
            exported_files["led_glare_cap_stl"] = "led_glare_cap.stl"
        if artifacts.battery_box_print is not None:
            bbox_stl = run_dir / "battery_box.stl"
            artifacts.battery_box_print.export(bbox_stl, file_type="stl")
            exported_files["battery_box_stl"] = "battery_box.stl"
        if artifacts.battery_cover_print is not None:
            bcov_stl = run_dir / "battery_cover.stl"
            artifacts.battery_cover_print.export(bcov_stl, file_type="stl")
            exported_files["battery_cover_stl"] = "battery_cover.stl"
        if artifacts.wire_spine_print is not None:
            spine_stl = run_dir / "wire_spine.stl"
            artifacts.wire_spine_print.export(spine_stl, file_type="stl")
            exported_files["wire_spine_stl"] = "wire_spine.stl"
        for idx, panel_mesh in enumerate(artifacts.panel_meshes_print, start=1):
            pname = f"panel_{idx}.stl"
            panel_mesh.export(run_dir / pname, file_type="stl")
            exported_files[f"panel_{idx}_stl"] = pname

    if artifacts.fused_mesh is not None:
        fused_check = validate_mesh(artifacts.fused_mesh, name="lamp_single_body", strict=True)
        mesh_reports["lamp_single_body"] = fused_check.to_dict()
        fused_stl = run_dir / "lamp_single_body.stl"
        artifacts.fused_mesh.export(fused_stl, file_type="stl")
        exported_files["lamp_single_body_stl"] = "lamp_single_body.stl"

    # 3. Export multi-object 3MF print plate (all parts laid out flat on Z=0, fits 256x256 bed)
    assembly_3mf = run_dir / "lamp_assembly.3mf"
    scene = trimesh.Scene()
    if is_wall_hex:
        gap_mm = 8.0
        # Top row: base + optional cap + optional battery_box (1..3 hex bodies side-by-side)
        top_row_parts: list[tuple[str, trimesh.Trimesh]] = [("base", artifacts.base_mesh)]
        if artifacts.cap_mesh_print is not None:
            top_row_parts.append(("cap", artifacts.cap_mesh_print))
        if artifacts.battery_box_print is not None:
            top_row_parts.append(("battery_box", artifacts.battery_box_print))
        row1_w = sum(float(m.extents[0]) for _, m in top_row_parts) + gap_mm * (
            len(top_row_parts) - 1
        )
        row1_h = max(float(m.extents[1]) for _, m in top_row_parts)
        row1_cy = row1_h / 2.0 + gap_mm
        cur_x = -row1_w / 2.0
        for part_name, part_mesh in top_row_parts:
            p_copy = part_mesh.copy()
            pw = float(p_copy.extents[0])
            cx = cur_x + pw / 2.0
            p_copy.apply_translation(
                [
                    cx - 0.5 * (float(p_copy.bounds[0, 0]) + float(p_copy.bounds[1, 0])),
                    row1_cy - 0.5 * (float(p_copy.bounds[0, 1]) + float(p_copy.bounds[1, 1])),
                    -float(p_copy.bounds[0, 2]),
                ]
            )
            scene.add_geometry(p_copy, node_name=part_name, geom_name=part_name)
            cur_x += pw + gap_mm

        # Bottom rows: 6 flat panels in 2 compact rows of 3 + small LED/battery hardware beside them
        p_ext_x = max(float(p.extents[0]) for p in artifacts.panel_meshes_print)
        p_ext_y = max(float(p.extents[1]) for p in artifacts.panel_meshes_print)
        aux_parts: list[tuple[str, trimesh.Trimesh]] = []
        if artifacts.battery_cover_print is not None:
            aux_parts.append(("battery_cover", artifacts.battery_cover_print))
        if artifacts.led_glare_cap_print is not None:
            aux_parts.append(("led_glare_cap", artifacts.led_glare_cap_print))
        if artifacts.led_collar_print is not None:
            aux_parts.append(("led_collar", artifacts.led_collar_print))
        elif artifacts.wire_spine_print is not None:
            aux_parts.append(("wire_spine", artifacts.wire_spine_print))
        aux_w = max((float(m.extents[0]) for _, m in aux_parts), default=0.0)
        grid_w = 3.0 * p_ext_x + 2.0 * gap_mm
        bot_total_w = grid_w + (gap_mm + aux_w if aux_w > 0.0 else 0.0)
        grid_left = -bot_total_w / 2.0
        for idx, p_mesh in enumerate(artifacts.panel_meshes_print):
            row = idx // 3
            col = idx % 3
            px = grid_left + p_ext_x / 2.0 + col * (p_ext_x + gap_mm)
            py = -(p_ext_y / 2.0) - row * (p_ext_y + gap_mm)
            p_copy = p_mesh.copy()
            p_copy.apply_translation(
                [
                    px - 0.5 * (float(p_copy.bounds[0, 0]) + float(p_copy.bounds[1, 0])),
                    py - 0.5 * (float(p_copy.bounds[0, 1]) + float(p_copy.bounds[1, 1])),
                    -float(p_copy.bounds[0, 2]),
                ]
            )
            pname = f"panel_{idx + 1}"
            scene.add_geometry(p_copy, node_name=pname, geom_name=pname)
        if aux_parts:
            aux_x = grid_left + grid_w + gap_mm + aux_w / 2.0
            cur_y = -float(aux_parts[0][1].extents[1]) / 2.0
            for aux_idx, (aux_name, aux_mesh) in enumerate(aux_parts):
                aux_copy = aux_mesh.copy()
                if aux_idx > 0:
                    prev_h = float(aux_parts[aux_idx - 1][1].extents[1])
                    cur_y -= prev_h / 2.0 + gap_mm + float(aux_copy.extents[1]) / 2.0
                aux_copy.apply_translation(
                    [
                        aux_x
                        - 0.5 * (float(aux_copy.bounds[0, 0]) + float(aux_copy.bounds[1, 0])),
                        cur_y
                        - 0.5 * (float(aux_copy.bounds[0, 1]) + float(aux_copy.bounds[1, 1])),
                        -float(aux_copy.bounds[0, 2]),
                    ]
                )
                scene.add_geometry(aux_copy, node_name=aux_name, geom_name=aux_name)
    else:
        base_plate = artifacts.base_mesh.copy()
        shade_plate = artifacts.shade_mesh_print.copy()
        gap_mm = 14.0
        base_max_x = float(base_plate.bounds[1, 0])
        shade_min_x = float(shade_plate.bounds[0, 0])
        shift_x = base_max_x - shade_min_x + gap_mm
        shade_plate.apply_translation([shift_x, 0.0, 0.0])
        total_mid_x = 0.5 * (float(base_plate.bounds[0, 0]) + float(shade_plate.bounds[1, 0]))
        base_plate.apply_translation([-total_mid_x, 0.0, 0.0])
        shade_plate.apply_translation([-total_mid_x, 0.0, 0.0])
        scene.add_geometry(base_plate, node_name="base", geom_name="base")
        scene.add_geometry(shade_plate, node_name="shade", geom_name="shade")
    scene.export(assembly_3mf, file_type="3mf")
    exported_files["lamp_assembly_3mf"] = "lamp_assembly.3mf"

    # 4. Round-trip reload exported geometry to verify serialized meshes throw accurate shadow
    reloaded_shade = trimesh.load_mesh(shade_stl, file_type="stl")
    reloaded_shade.apply_transform(artifacts.shade_print_to_world_matrix)
    is_wall_mount = geo.lamp_type in ("wall_mount", "wall_box", "wall_round", "wall_hex")
    extra_occluders: list[trimesh.Trimesh] = []
    if is_wall_hex:
        extra_occluders.append(
            artifacts.base_mesh_world
            if artifacts.base_mesh_world is not None
            else artifacts.base_mesh
        )
        if artifacts.battery_box_world is not None:
            extra_occluders.append(artifacts.battery_box_world)
        if artifacts.cap_mesh_world is not None:
            extra_occluders.append(artifacts.cap_mesh_world)

    sim = simulate_wall_shadow(
        shade_mesh_world=reloaded_shade,
        led_z_mm=geo.led_z_mm,
        wall_distance_mm=geo.wall_distance_mm,
        proj_width_mm=geo.projection_width_mm,
        raw_solid_mask=artifacts.segmentation.solid_mask,
        repaired_solid_mask=artifacts.connectivity.solid_mask,
        window_mask=artifacts.segmentation.window_mask,
        polarity=sil.polarity,
        wall_mount=is_wall_mount,
        repeat_count=geo.repeat_count,
        extra_occluder_meshes=extra_occluders or None,
    )

    soft_preview = render_soft_shadow_preview(
        shade_mesh_world=reloaded_shade,
        led_z_mm=geo.led_z_mm,
        wall_distance_mm=geo.wall_distance_mm,
        proj_width_mm=geo.projection_width_mm,
        emitter_diameter_mm=preset.emitter_diameter_mm,
        resolution=min(512, sil.canvas_resolution),
        wall_mount=is_wall_mount,
        window_mask=artifacts.segmentation.window_mask,
        repeat_count=geo.repeat_count,
        extra_occluder_meshes=extra_occluders or None,
        physical_falloff=False,
    )

    # 5. Export visual masks, shadow preview, and vector SVG
    mask_raw_path = run_dir / "mask_raw.png"
    mask_bridged_path = run_dir / "mask_bridged.png"
    shadow_preview_path = run_dir / "shadow_preview.png"
    svg_path = run_dir / "unfolded_stencil.svg"

    Image.fromarray((artifacts.segmentation.solid_mask * 255).astype(np.uint8), mode="L").save(
        mask_raw_path
    )
    _write_bridged_mask_png(
        artifacts.connectivity.solid_mask,
        artifacts.connectivity.bridges_mask,
        mask_bridged_path,
    )
    Image.fromarray(soft_preview, mode="RGB").save(shadow_preview_path)
    _write_unfolded_svg(artifacts.cutout_polygons, geo.projection_width_mm, svg_path)

    exported_files.update(
        {
            "mask_raw_png": "mask_raw.png",
            "mask_bridged_png": "mask_bridged.png",
            "shadow_preview_png": "shadow_preview.png",
            "unfolded_stencil_svg": "unfolded_stencil.svg",
        }
    )

    if is_wall_mount:
        realistic_preview = render_soft_shadow_preview(
            shade_mesh_world=reloaded_shade,
            led_z_mm=geo.led_z_mm,
            wall_distance_mm=geo.wall_distance_mm,
            proj_width_mm=geo.projection_width_mm,
            emitter_diameter_mm=preset.emitter_diameter_mm,
            resolution=min(512, sil.canvas_resolution),
            wall_mount=True,
            window_mask=artifacts.segmentation.window_mask,
            repeat_count=geo.repeat_count,
            extra_occluder_meshes=extra_occluders or None,
            physical_falloff=True,
        )
        realistic_path = run_dir / "shadow_preview_realistic.png"
        Image.fromarray(realistic_preview, mode="RGB").save(realistic_path)
        exported_files["shadow_preview_realistic_png"] = "shadow_preview_realistic.png"

    file_hashes = {name: _sha256_file(run_dir / name) for name in exported_files.values()}
    if is_wall_mount:
        r_proj_outer = geo.projection_width_mm / 2.0
        penumbra_mm = compute_penumbra_mm(
            emitter_diameter_mm=preset.emitter_diameter_mm,
            wall_radius_mm=geo.outer_radius_mm,
            wall_distance_mm=max(geo.outer_radius_mm + 1.0, r_proj_outer),
        )
        min_ray_elev_deg = math.degrees(math.atan2(geo.led_z_mm, max(1.0, r_proj_outer)))
        max_mag = r_proj_outer / max(1.0, geo.outer_radius_mm)
    else:
        penumbra_mm = compute_penumbra_mm(
            emitter_diameter_mm=preset.emitter_diameter_mm,
            wall_radius_mm=geo.outer_radius_mm,
            wall_distance_mm=geo.wall_distance_mm,
        )
        min_ray_elev_deg = 0.0
        max_mag = geo.wall_distance_mm / max(1.0, geo.outer_radius_mm)

    all_watertight = all(bool(r["is_watertight"]) for r in mesh_reports.values())
    all_single = all(int(r["connected_components"]) == 1 for r in mesh_reports.values())

    metrics_dict: dict[str, object] = {
        "stencil_iou": sim.stencil_iou,
        "target_iou": sim.target_iou,
        "mirrored_target_iou": sim.mirrored_target_iou,
        "min_stencil_iou": cfg.min_stencil_iou,
        "penumbra_mm": round(penumbra_mm, 2),
        "min_ray_elevation_deg": round(min_ray_elev_deg, 2),
        "max_magnification": round(max_mag, 2),
        "initial_islands": artifacts.connectivity.initial_islands,
        "bridges_added": artifacts.connectivity.bridges_added,
        "remaining_islands": artifacts.connectivity.remaining_islands,
        "removed_pinholes": artifacts.connectivity.removed_pinholes,
        "removed_specks": artifacts.connectivity.removed_specks,
        "polygon_count": len(artifacts.cutout_polygons),
        "all_meshes_watertight": all_watertight,
        "all_single_component": all_single,
        "passed_optical_gate": sim.stencil_iou >= cfg.min_stencil_iou,
    }
    if artifacts.extra_metadata:
        metrics_dict.update(artifacts.extra_metadata)

    report: dict[str, object] = {
        "run_id": resolved_id,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "segmentation_method": artifacts.segmentation.method,
        "used_ai": artifacts.segmentation.used_ai,
        "config": cfg.model_dump(),
        "metrics": metrics_dict,
        "meshes": mesh_reports,
        "files": exported_files,
        "sha256": file_hashes,
    }

    report_path = run_dir / "report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return run_dir, report
