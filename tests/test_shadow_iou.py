"""End-to-end Shadow IoU and orientation (anti-mirror-flip) verification."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh

from pipeline.config import (
    PROJECT_ROOT,
    LampGeometryConfig,
    PipelineConfig,
    SilhouetteConfig,
)
from pipeline.export.writers import export_run
from pipeline.geometry.builder import build_lamp
from pipeline.validation.shadow_sim import simulate_wall_shadow

CAT_IMG = PROJECT_ROOT / "source" / "examples" / "asymmetric_cat.png"
MANDALA_IMG = PROJECT_ROOT / "source" / "examples" / "circular_mandala.png"


def test_asymmetric_cat_shadow_iou_and_orientation(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(ai_mode="never", canvas_resolution=512),
        geometry=LampGeometryConfig(lamp_type="cylinder", assembly_mode="split-parts"),
    )
    artifacts = build_lamp(CAT_IMG, cfg)

    # Cat eyes must trigger floating island auto-bridging.
    assert artifacts.connectivity.initial_islands >= 2
    assert artifacts.connectivity.bridges_added >= 2
    assert artifacts.connectivity.remaining_islands == 0

    run_dir, report = export_run(artifacts, run_id="cat-iou", outputs_dir=tmp_path)
    metrics = report["metrics"]
    assert metrics["passed_optical_gate"] is True

    # Independently reload exported STL bytes from disk and re-simulate.
    reloaded = trimesh.load_mesh(run_dir / "shade.stl", file_type="stl")
    reloaded.apply_translation([0.0, 0.0, artifacts.shade_z_offset_mm])

    sim = simulate_wall_shadow(
        shade_mesh_world=reloaded,
        led_z_mm=cfg.geometry.led_z_mm,
        wall_distance_mm=cfg.geometry.wall_distance_mm,
        proj_width_mm=cfg.geometry.projection_width_mm,
        raw_solid_mask=artifacts.segmentation.solid_mask,
        repaired_solid_mask=artifacts.connectivity.solid_mask,
        window_mask=artifacts.segmentation.window_mask,
        polarity=cfg.silhouette.polarity,
    )

    assert sim.stencil_iou >= 0.92, f"Expected stencil_iou >= 0.92, got {sim.stencil_iou}"
    assert sim.target_iou >= 0.85, f"Expected target_iou >= 0.85, got {sim.target_iou}"
    assert sim.mirrored_target_iou < 0.65, (
        f"Mirror-flip check failed: mirrored_target_iou={sim.mirrored_target_iou}"
    )


def test_wall_mount_circular_mandala_360_shadow_iou(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(
            ai_mode="never",
            canvas_resolution=1024,
            simplify_tolerance_mm=0.06,
        ),
        geometry=LampGeometryConfig(
            lamp_type="wall_mount",
            assembly_mode="split-parts",
            led_preset="point_led_5mm",
            projection_width_mm=420.0,
        ),
    )
    artifacts = build_lamp(MANDALA_IMG, cfg)
    assert artifacts.connectivity.remaining_islands == 0

    run_dir, report = export_run(artifacts, run_id="wall-mandala-iou", outputs_dir=tmp_path)
    metrics = report["metrics"]
    assert metrics["all_meshes_watertight"] is True
    assert metrics["all_single_component"] is True
    assert metrics["stencil_iou"] >= 0.92, (
        f"Expected wall_mount stencil_iou >= 0.92, got {metrics['stencil_iou']}"
    )

    reloaded = trimesh.load_mesh(run_dir / "shade.stl", file_type="stl")
    assert reloaded.is_watertight
    assert reloaded.is_winding_consistent
    assert len(reloaded.split(only_watertight=False)) == 1


def test_wall_mount_picture_sector_planar_and_arc(tmp_path: Path) -> None:
    # 1. Planar upright picture strictly confined inside 100 deg top sector
    cfg_planar = PipelineConfig(
        silhouette=SilhouetteConfig(ai_mode="never", canvas_resolution=512),
        geometry=LampGeometryConfig(
            lamp_type="wall_mount",
            assembly_mode="split-parts",
            led_preset="point_led_5mm",
            projection_width_mm=500.0,
            wall_sector_angle_deg=100.0,
            wall_sector_center_deg=90.0,
            wall_sector_mapping="planar",
        ),
    )
    art_p = build_lamp(CAT_IMG, cfg_planar)
    run_p, rep_p = export_run(art_p, run_id="wall-cat-planar-100", outputs_dir=tmp_path)
    mp = rep_p["metrics"]
    assert mp["all_meshes_watertight"] is True
    assert mp["all_single_component"] is True
    assert mp["stencil_iou"] >= 0.92, f"planar stencil_iou={mp['stencil_iou']}"
    assert mp["mirrored_target_iou"] < 0.70, f"planar mirrored={mp['mirrored_target_iou']}"

    reloaded_p = trimesh.load_mesh(run_p / "shade.stl", file_type="stl")
    reloaded_p.apply_transform(art_p.shade_print_to_world_matrix)
    sim_p = simulate_wall_shadow(
        shade_mesh_world=reloaded_p,
        led_z_mm=cfg_planar.geometry.led_z_mm,
        wall_distance_mm=cfg_planar.geometry.wall_distance_mm,
        proj_width_mm=cfg_planar.geometry.projection_width_mm,
        raw_solid_mask=art_p.segmentation.solid_mask,
        repaired_solid_mask=art_p.connectivity.solid_mask,
        window_mask=art_p.segmentation.window_mask,
        polarity=cfg_planar.silhouette.polarity,
        wall_mount=True,
    )
    rows, cols = np.where(sim_p.lit_mask > 0)
    assert rows.size > 0
    center = (512 - 1) / 2.0
    ang_deg = np.degrees(np.arctan2(center - rows, cols - center))
    delta_deg = np.abs((ang_deg - 90.0 + 180.0) % 360.0 - 180.0)
    assert float(delta_deg.max()) <= 52.0, f"Lit pixel leaked outside 100 deg: {delta_deg.max()}"

    # 2. Polar fan / arc picture strictly confined inside 180 deg upper semicircle
    cfg_arc = PipelineConfig(
        silhouette=SilhouetteConfig(ai_mode="never", canvas_resolution=512),
        geometry=LampGeometryConfig(
            lamp_type="wall_mount",
            assembly_mode="split-parts",
            led_preset="point_led_5mm",
            projection_width_mm=460.0,
            wall_sector_angle_deg=180.0,
            wall_sector_center_deg=90.0,
            wall_sector_mapping="arc",
        ),
    )
    art_a = build_lamp(CAT_IMG, cfg_arc)
    run_a, rep_a = export_run(art_a, run_id="wall-cat-arc-180", outputs_dir=tmp_path)
    ma = rep_a["metrics"]
    assert ma["all_meshes_watertight"] is True
    assert ma["all_single_component"] is True
    assert ma["stencil_iou"] >= 0.92, f"arc stencil_iou={ma['stencil_iou']}"

    reloaded_a = trimesh.load_mesh(run_a / "shade.stl", file_type="stl")
    reloaded_a.apply_transform(art_a.shade_print_to_world_matrix)
    sim_a = simulate_wall_shadow(
        shade_mesh_world=reloaded_a,
        led_z_mm=cfg_arc.geometry.led_z_mm,
        wall_distance_mm=cfg_arc.geometry.wall_distance_mm,
        proj_width_mm=cfg_arc.geometry.projection_width_mm,
        raw_solid_mask=art_a.segmentation.solid_mask,
        repaired_solid_mask=art_a.connectivity.solid_mask,
        window_mask=art_a.segmentation.window_mask,
        polarity=cfg_arc.silhouette.polarity,
        wall_mount=True,
    )
    rows_a, _ = np.where(sim_a.lit_mask > 0)
    assert rows_a.size > 0
    assert int(rows_a.max()) <= 512 // 2 + 3, f"Arc light leaked downward: row={rows_a.max()}"
    assert math.isfinite(ma["stencil_iou"])
