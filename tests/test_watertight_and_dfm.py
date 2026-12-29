"""Tests for watertightness, single-component DFM, 3MF round-trip, and promotion gates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import trimesh

from pipeline.config import (
    PROJECT_ROOT,
    LampGeometryConfig,
    PipelineConfig,
    SilhouetteConfig,
)
from pipeline.export.promoter import PromotionError, promote_run
from pipeline.export.writers import export_run
from pipeline.geometry.builder import build_lamp
from pipeline.validation.mesh_checks import MeshValidationError, validate_mesh

CAT_IMG = PROJECT_ROOT / "source" / "examples" / "asymmetric_cat.png"
MANDALA_IMG = PROJECT_ROOT / "source" / "examples" / "circular_mandala.png"


@pytest.mark.parametrize(
    ("lamp_type", "assembly_mode", "repeat_count"),
    [
        ("cylinder", "split-parts", 1),
        ("cylinder", "single-body", 1),
        ("box", "split-parts", 1),
        ("cylinder", "split-parts", 2),
        ("wall_mount", "split-parts", 1),
        ("wall_mount", "single-body", 1),
    ],
)
def test_generated_lamps_are_watertight_single_component(
    tmp_path: Path,
    lamp_type: str,
    assembly_mode: str,
    repeat_count: int,
) -> None:
    is_wall = lamp_type == "wall_mount"
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(ai_mode="never", canvas_resolution=256),
        geometry=LampGeometryConfig(
            lamp_type=lamp_type,
            assembly_mode=assembly_mode,
            repeat_count=repeat_count,
            cylinder_sections=72,
            led_preset="point_led_5mm" if is_wall else "led_tealight_38mm",
            projection_width_mm=420.0 if is_wall else 220.0,
        ),
    )
    artifacts = build_lamp(MANDALA_IMG if is_wall else CAT_IMG, cfg)
    run_dir, report = export_run(
        artifacts,
        run_id=f"{lamp_type}-{assembly_mode}-{repeat_count}",
        outputs_dir=tmp_path / "outputs",
    )

    metrics = report["metrics"]
    assert metrics["all_meshes_watertight"] is True
    assert metrics["all_single_component"] is True
    assert metrics["remaining_islands"] == 0

    for fname in ("shade.stl", "base.stl"):
        mesh = trimesh.load_mesh(run_dir / fname, file_type="stl")
        chk = validate_mesh(mesh, name=fname, strict=True)
        assert chk.is_watertight
        assert chk.is_winding_consistent
        assert chk.volume_mm3 > 0.0
        assert chk.connected_components == 1
        assert chk.z_min_mm >= -1e-2

    if assembly_mode == "single-body":
        fused = trimesh.load_mesh(run_dir / "lamp_single_body.stl", file_type="stl")
        chk = validate_mesh(fused, name="lamp_single_body.stl", strict=True)
        assert chk.is_watertight
        assert chk.connected_components == 1

    # Verify multi-object 3MF loads back cleanly
    loaded_3mf = trimesh.load(run_dir / "lamp_assembly.3mf", file_type="3mf")
    assert isinstance(loaded_3mf, trimesh.Scene)
    assert len(loaded_3mf.geometry) >= 2


def test_validate_mesh_rejects_open_box() -> None:
    box = trimesh.creation.box(extents=[10.0, 10.0, 10.0])
    open_box = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[:-1], process=True)
    with pytest.raises(MeshValidationError, match="not watertight"):
        validate_mesh(open_box, name="open_box", strict=True)


def test_promoter_accepts_valid_run_and_rejects_corrupted_run(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(ai_mode="never", canvas_resolution=256),
        geometry=LampGeometryConfig(cylinder_sections=72),
    )
    artifacts = build_lamp(CAT_IMG, cfg)
    out_dir = tmp_path / "outputs"
    prod_dir = tmp_path / "production"
    run_dir, _ = export_run(artifacts, run_id="valid-run", outputs_dir=out_dir)

    promoted = promote_run(
        "valid-run",
        name="cat-prod",
        outputs_dir=out_dir,
        production_dir=prod_dir,
    )
    assert (promoted / "shade.stl").exists()
    assert (promoted / "base.stl").exists()
    assert (promoted / "lamp_assembly.3mf").exists()
    assert (promoted / "manifest.json").exists()

    # Tamper with STL bytes -> SHA-256 check must reject
    (run_dir / "shade.stl").write_bytes((run_dir / "shade.stl").read_bytes() + b"\x00")
    with pytest.raises(PromotionError, match="SHA-256 mismatch"):
        promote_run("valid-run", name="tampered", outputs_dir=out_dir, production_dir=prod_dir)

    # Report marking non-watertight -> must reject
    report_path = run_dir / "report.json"
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    rep["metrics"]["all_meshes_watertight"] = False
    report_path.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(PromotionError, match="watertight"):
        promote_run("valid-run", name="bad-mesh", outputs_dir=out_dir, production_dir=prod_dir)


def test_wall_hex_flat_panels_led_post_and_optical_gate(tmp_path: Path) -> None:
    """Verify wall_hex produces 9 watertight Z=0 parts (central post + collar + cap) & IoU>=0.92."""
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(
            ai_mode="never",
            polarity="light_silhouette",
            canvas_resolution=512,
            window_margin_ratio=0.04,
            simplify_tolerance_mm=0.08,
        ),
        geometry=LampGeometryConfig(
            lamp_type="wall_hex",
            assembly_mode="split-parts",
            led_preset="smd_point_1mm",
            inner_radius_mm=48.0,
            total_height_mm=60.0,
            led_z_mm=48.0,
            bottom_collar_height_mm=9.0,
            projection_width_mm=700.0,
            include_cap=True,
        ),
    )
    artifacts = build_lamp(MANDALA_IMG, cfg)
    out_dir = tmp_path / "outputs"
    prod_dir = tmp_path / "production"
    run_dir, report = export_run(artifacts, run_id="hex-mandala", outputs_dir=out_dir)

    metrics = report["metrics"]
    assert metrics["all_meshes_watertight"] is True
    assert metrics["all_single_component"] is True
    assert metrics["passed_optical_gate"] is True
    assert metrics["led_mount"] == "central_post"
    assert metrics["include_cap"] is True
    assert float(metrics["stencil_iou"]) >= 0.92
    assert float(metrics["min_ray_elevation_deg"]) >= 7.0

    expected_parts = [
        "base.stl",
        "cap.stl",
        "led_collar.stl",
        "led_glare_cap.stl",
        "panel_1.stl",
        "panel_2.stl",
        "panel_3.stl",
        "panel_4.stl",
        "panel_5.stl",
        "panel_6.stl",
    ]
    for fname in expected_parts:
        mesh = trimesh.load_mesh(run_dir / fname, file_type="stl")
        chk = validate_mesh(mesh, name=fname, strict=True)
        assert chk.is_watertight
        assert chk.connected_components == 1
        assert chk.z_min_mm >= -1e-2

    # Base includes central vertical LED post rising to led_z_mm - 6.0 mm
    base_mesh = trimesh.load_mesh(run_dir / "base.stl", file_type="stl")
    assert base_mesh.extents[2] >= cfg.geometry.led_z_mm - 6.5

    # All 6 flat panels lie flat on Z=0 with thin Z height == wall_thickness_mm
    for idx in range(1, 7):
        pm = trimesh.load_mesh(run_dir / f"panel_{idx}.stl", file_type="stl")
        assert pm.extents[2] <= cfg.geometry.wall_thickness_mm + 0.1

    # Verify 3MF print plate has all 10 parts and fits on a 256x256 mm build plate
    loaded_3mf = trimesh.load(run_dir / "lamp_assembly.3mf", file_type="3mf")
    assert isinstance(loaded_3mf, trimesh.Scene)
    assert len(loaded_3mf.geometry) == 10
    assert loaded_3mf.extents[0] <= 256.0
    assert loaded_3mf.extents[1] <= 256.0

    # Verify promotion copies cap, led_collar, and all 6 flat panels
    promoted = promote_run(
        "hex-mandala", name="hex-prod", outputs_dir=out_dir, production_dir=prod_dir
    )
    for fname in (*expected_parts, "lamp_assembly.3mf", "shadow_preview_realistic.png"):
        assert (promoted / fname).exists()


def test_wall_hex_capless_mode(tmp_path: Path) -> None:
    """Verify wall_hex with include_cap=False omits cap.stl and still passes optical gate."""
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(
            ai_mode="never",
            polarity="light_silhouette",
            canvas_resolution=512,
            window_margin_ratio=0.04,
            simplify_tolerance_mm=0.08,
        ),
        geometry=LampGeometryConfig(
            lamp_type="wall_hex",
            assembly_mode="split-parts",
            led_preset="point_led_5mm",
            inner_radius_mm=34.0,
            total_height_mm=76.0,
            led_z_mm=64.0,
            bottom_collar_height_mm=5.5,
            projection_width_mm=1000.0,
            include_cap=False,
        ),
    )
    artifacts = build_lamp(MANDALA_IMG, cfg)
    run_dir, report = export_run(
        artifacts, run_id="hex-mandala-nocap", outputs_dir=tmp_path / "outputs"
    )
    assert not (run_dir / "cap.stl").exists()
    assert (run_dir / "base.stl").exists()
    assert (run_dir / "led_collar.stl").exists()
    assert (run_dir / "led_glare_cap.stl").exists()
    assert report["metrics"]["include_cap"] is False
    assert report["metrics"]["passed_optical_gate"] is True
    assert float(report["metrics"]["stencil_iou"]) >= 0.92
    loaded_3mf = trimesh.load(run_dir / "lamp_assembly.3mf", file_type="3mf")
    assert isinstance(loaded_3mf, trimesh.Scene)
    assert len(loaded_3mf.geometry) == 9


def test_wall_hex_battery_3aaa_mode(tmp_path: Path) -> None:
    """Verify wall_hex battery_3aaa produces watertight rear battery box + cover and IoU >= 0.92."""
    cfg = PipelineConfig(
        silhouette=SilhouetteConfig(
            ai_mode="never",
            polarity="light_silhouette",
            canvas_resolution=512,
            window_margin_ratio=0.04,
            simplify_tolerance_mm=0.08,
        ),
        geometry=LampGeometryConfig(
            lamp_type="wall_hex",
            assembly_mode="split-parts",
            power_mode="battery_3aaa",
            led_preset="smd_point_1mm",
            inner_radius_mm=34.0,
            total_height_mm=92.5,
            led_z_mm=80.5,
            bottom_collar_height_mm=22.0,
            projection_width_mm=1000.0,
            include_cap=False,
        ),
    )
    artifacts = build_lamp(MANDALA_IMG, cfg)
    run_dir, report = export_run(
        artifacts, run_id="hex-mandala-3aaa", outputs_dir=tmp_path / "outputs"
    )
    assert report["metrics"]["power_mode"] == "battery_3aaa"
    assert report["metrics"]["all_meshes_watertight"] is True
    assert report["metrics"]["all_single_component"] is True
    assert report["metrics"]["passed_optical_gate"] is True
    assert float(report["metrics"]["stencil_iou"]) >= 0.92

    for fname in ("battery_box.stl", "battery_cover.stl", "base.stl", "led_glare_cap.stl"):
        mesh = trimesh.load_mesh(run_dir / fname, file_type="stl")
        chk = validate_mesh(mesh, name=fname, strict=True)
        assert chk.is_watertight
        assert chk.connected_components == 1
        assert chk.z_min_mm >= -1e-2

    loaded_3mf = trimesh.load(run_dir / "lamp_assembly.3mf", file_type="3mf")
    assert isinstance(loaded_3mf, trimesh.Scene)
    assert len(loaded_3mf.geometry) == 11
    assert loaded_3mf.extents[0] <= 256.0
    assert loaded_3mf.extents[1] <= 256.0
