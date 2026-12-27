"""Integration tests for Typer CLI commands and FastAPI web endpoints."""

from __future__ import annotations

from pathlib import Path

import trimesh
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from pipeline.cli import app as cli_app
from pipeline.config import PROJECT_ROOT
from pipeline.web.app import app as web_app

CAT_IMG = PROJECT_ROOT / "source" / "examples" / "asymmetric_cat.png"
SEKTOR_STENCIL_IMG = PROJECT_ROOT / "source" / "sektor_gaza_stencil.png"
runner = CliRunner()


def test_cli_extract_and_validate(tmp_path: Path) -> None:
    out_dir = tmp_path / "extracted"
    res = runner.invoke(
        cli_app,
        ["extract", str(CAT_IMG), "--out-dir", str(out_dir), "--ai-mode", "never"],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "mask_raw.png").exists()
    assert (out_dir / "mask_bridged.png").exists()


def test_web_api_health_presets_and_generate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json() == {"status": "ok"}

    presets_resp = client.get("/api/presets")
    assert presets_resp.status_code == 200
    assert "led_tealight_38mm" in presets_resp.json()["presets"]

    with CAT_IMG.open("rb") as f:
        gen_resp = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "cylinder",
                "assembly_mode": "split-parts",
                "polarity": "light_silhouette",
                "led_preset": "led_tealight_38mm",
                "ai_mode": "never",
            },
        )
    assert gen_resp.status_code == 200, gen_resp.text
    payload = gen_resp.json()
    run_id = payload["run_id"]
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["stencil_iou"] >= 0.92

    stl_resp = client.get(f"/api/runs/{run_id}/files/shade.stl")
    assert stl_resp.status_code == 200
    assert len(stl_resp.content) > 1000

    # Path traversal must be rejected
    bad_resp = client.get(f"/api/runs/{run_id}/files/../../pyproject.toml")
    assert bad_resp.status_code in (400, 404)


def test_web_ui_uses_backend_file_keys_and_handles_complex_stencil(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    html = client.get("/").text
    assert "shade_stl" in html
    assert "mask_bridged_png" in html
    assert "shadow_preview_png" in html

    with SEKTOR_STENCIL_IMG.open("rb") as f:
        resp = client.post(
            "/api/generate",
            files={"file": ("sektor_gaza_stencil.png", f, "image/png")},
            data={
                "lamp_type": "cylinder",
                "assembly_mode": "split-parts",
                "polarity": "light_silhouette",
                "led_preset": "led_tealight_38mm",
                "ai_mode": "auto",
                "wall_thickness_mm": "1.6",
                "projection_width_mm": "400",
                "wall_distance_mm": "500",
                "repeat_count": "1",
                "invert": "false",
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    run_id = payload["run_id"]
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["all_single_component"] is True

    shade_resp = client.get(payload["files"]["shade_stl"])
    assert shade_resp.status_code == 200
    reloaded = trimesh.load_mesh(tmp_path / "outputs" / run_id / "shade.stl", file_type="stl")
    assert reloaded.is_watertight
    assert reloaded.is_winding_consistent


def test_web_api_wall_mount_sector_projection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    with CAT_IMG.open("rb") as f:
        resp = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "wall_mount",
                "assembly_mode": "split-parts",
                "polarity": "light_silhouette",
                "led_preset": "point_led_5mm",
                "ai_mode": "never",
                "projection_width_mm": "480",
                "wall_sector_angle_deg": "110",
                "wall_sector_center_deg": "90",
                "wall_sector_mapping": "planar",
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["all_single_component"] is True
    assert payload["report"]["metrics"]["stencil_iou"] >= 0.92


def test_web_api_wall_round_custom_lamp_position(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    html = client.get("/").text
    assert 'lang="ru"' in html
    assert "composerCanvas" in html
    assert "lamp_center_x" in html

    with CAT_IMG.open("rb") as f:
        resp = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "wall_round",
                "assembly_mode": "split-parts",
                "polarity": "dark_shadow",
                "led_preset": "point_led_5mm",
                "ai_mode": "never",
                "projection_width_mm": "850",
                "total_height_mm": "46",
                "lamp_center_x": "0.52",
                "lamp_center_y": "0.62",
                "subject_scale": "0.95",
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["all_single_component"] is True
    assert payload["report"]["metrics"]["stencil_iou"] >= 0.92
    assert payload["report"]["meshes"]["shade"]["extents_mm"][2] <= 47.0


def test_web_api_preview_mask_and_wall_box_3mf_layout(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    with CAT_IMG.open("rb") as f:
        prev_resp = client.post(
            "/api/preview-mask",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "polarity": "dark_shadow",
                "ai_mode": "never",
                "threshold": "128",
                "seam_stitch_px": "4",
                "no_bridges": "true",
            },
        )
    assert prev_resp.status_code == 200, prev_resp.text
    prev = prev_resp.json()
    assert prev["preview_data_url"].startswith("data:image/png;base64,")
    assert 0.05 <= prev["optimal_lamp_center_x"] <= 0.95
    assert 0.05 <= prev["optimal_lamp_center_y"] <= 0.95

    with CAT_IMG.open("rb") as f:
        resp = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "wall_box",
                "assembly_mode": "split-parts",
                "polarity": "dark_shadow",
                "led_preset": "point_led_5mm",
                "ai_mode": "never",
                "projection_width_mm": "850",
                "total_height_mm": "46",
                "no_bridges": "true",
                "seam_stitch_px": "4",
            },
        )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    run_id = payload["run_id"]
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["all_single_component"] is True
    assert payload["report"]["metrics"]["stencil_iou"] >= 0.92

    # Verify 3MF lays out base and shade side-by-side without X overlap
    scene = trimesh.load(tmp_path / "outputs" / run_id / "lamp_assembly.3mf", file_type="3mf")
    geoms = list(scene.geometry.values())
    assert len(geoms) == 2
    b0, b1 = sorted((g.bounds for g in geoms), key=lambda b: float(b[0, 0]))
    assert float(b1[0, 0]) > float(b0[1, 0]) + 5.0


def test_wall_mount_repeat_count_validation_and_shadow_sim(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("pipeline.web.app.OUTPUTS_DIR", tmp_path / "outputs")
    monkeypatch.setattr("pipeline.web.app.PRODUCTION_DIR", tmp_path / "production")
    client = TestClient(web_app)

    # Overlapping sectors must be rejected cleanly with HTTP 400
    with CAT_IMG.open("rb") as f:
        bad = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "wall_mount",
                "led_preset": "point_led_5mm",
                "ai_mode": "never",
                "projection_width_mm": "480",
                "wall_sector_angle_deg": "120",
                "repeat_count": "4",
            },
        )
    assert bad.status_code == 400

    # Non-overlapping 2-way repeat must succeed and pass optical gate
    with CAT_IMG.open("rb") as f:
        ok = client.post(
            "/api/generate",
            files={"file": ("asymmetric_cat.png", f, "image/png")},
            data={
                "lamp_type": "wall_mount",
                "led_preset": "point_led_5mm",
                "ai_mode": "never",
                "projection_width_mm": "480",
                "wall_sector_angle_deg": "100",
                "wall_sector_center_deg": "90",
                "wall_sector_mapping": "planar",
                "repeat_count": "2",
            },
        )
    assert ok.status_code == 200, ok.text
    payload = ok.json()
    assert payload["report"]["metrics"]["all_meshes_watertight"] is True
    assert payload["report"]["metrics"]["stencil_iou"] >= 0.92
