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
