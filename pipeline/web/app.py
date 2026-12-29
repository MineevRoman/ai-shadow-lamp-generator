"""FastAPI server exposing silhouette generation, STL downloads, and promotion."""

from __future__ import annotations

import base64
import io
import shutil
import tempfile
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from pydantic import ValidationError

from pipeline.config import (
    OUTPUTS_DIR,
    PRODUCTION_DIR,
    LampGeometryConfig,
    PipelineConfig,
    SilhouetteConfig,
    load_led_presets,
)
from pipeline.export.promoter import PromotionError, promote_run
from pipeline.export.writers import export_run
from pipeline.geometry.builder import build_lamp
from pipeline.silhouette.connectivity import find_optimal_lamp_center, repair_connectivity
from pipeline.silhouette.segmenter import extract_silhouette

STATIC_DIR = Path(__file__).resolve().parent / "static"

app = FastAPI(title="AI Shadow Lamp Generator (silhouette-forge)", version="0.1.0")


@app.get("/")
def index() -> FileResponse:
    html = STATIC_DIR / "index.html"
    if not html.exists():
        raise HTTPException(status_code=404, detail="Web UI index.html not found")
    return FileResponse(html, media_type="text/html")


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/presets")
def presets() -> dict[str, object]:
    loaded = load_led_presets()
    return {
        "presets": {k: v.model_dump() for k, v in loaded.items()},
        "defaults": {
            "geometry": LampGeometryConfig().model_dump(),
            "silhouette": SilhouetteConfig().model_dump(),
        },
    }


@app.post("/api/preview-mask")
async def preview_mask(
    file: UploadFile = File(...),
    polarity: Literal["light_silhouette", "dark_shadow"] = Form("dark_shadow"),
    ai_mode: Literal["auto", "always", "never"] = Form("auto"),
    threshold: int = Form(128),
    seam_stitch_px: int = Form(0),
    no_bridges: bool = Form(True),
    invert: bool = Form(False),
) -> dict[str, object]:
    """Fast 2D stencil preview + automatic optimal lamp-center detection (< 0.5s)."""
    suffix = Path(file.filename or "upload.png").suffix or ".png"
    try:
        sil_cfg = SilhouetteConfig(
            ai_mode=ai_mode,
            polarity=polarity,
            threshold=threshold,
            invert=invert,
            canvas_resolution=384,
            window_margin_ratio=0.04,
            no_bridges=no_bridges,
            seam_stitch_px=seam_stitch_px,
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        upload_path = Path(tmpdir) / f"input{suffix}"
        with upload_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            seg = extract_silhouette(upload_path, sil_cfg)
            conn = repair_connectivity(
                solid_mask_in=seg.solid_mask,
                wall_px_mm=0.35,
                min_bridge_width_mm=sil_cfg.min_bridge_width_mm,
                min_feature_area_mm2=sil_cfg.min_feature_area_mm2,
                no_bridges=sil_cfg.no_bridges,
                seam_stitch_px=sil_cfg.seam_stitch_px,
            )
            opt_x, opt_y, free_r = find_optimal_lamp_center(conn.solid_mask)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    # Render crisp dark-wall preview PNG (solid plastic = dark charcoal, open light = warm cream)
    vis = np.zeros((conn.solid_mask.shape[0], conn.solid_mask.shape[1], 3), dtype=np.uint8)
    vis[conn.solid_mask == 1] = (20, 24, 34)
    vis[conn.solid_mask == 0] = (248, 236, 206)
    vis[conn.bridges_mask == 1] = (249, 115, 22)
    buf = io.BytesIO()
    Image.fromarray(vis, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return {
        "preview_data_url": f"data:image/png;base64,{b64}",
        "optimal_lamp_center_x": opt_x,
        "optimal_lamp_center_y": opt_y,
        "free_radius_ratio": free_r,
        "initial_islands": conn.initial_islands,
        "bridges_added": conn.bridges_added,
        "method": seg.method,
    }


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    lamp_type: Literal["cylinder", "box", "wall_mount", "wall_box", "wall_round", "wall_hex"] = (
        Form("cylinder")
    ),
    assembly_mode: Literal["split-parts", "single-body"] = Form("split-parts"),
    polarity: Literal["light_silhouette", "dark_shadow"] = Form("light_silhouette"),
    led_preset: str = Form("led_tealight_38mm"),
    ai_mode: Literal["auto", "always", "never"] = Form("auto"),
    threshold: int = Form(128),
    wall_thickness_mm: float = Form(1.6),
    projection_width_mm: float = Form(220.0),
    wall_distance_mm: float = Form(250.0),
    wall_sector_angle_deg: float = Form(360.0),
    wall_sector_center_deg: float = Form(90.0),
    wall_sector_mapping: Literal["auto", "planar", "arc", "canvas"] = Form("auto"),
    repeat_count: int = Form(1),
    total_height_mm: float | None = Form(None),
    led_z_mm: float | None = Form(None),
    inner_radius_mm: float | None = Form(None),
    lamp_center_x: float = Form(0.5),
    lamp_center_y: float = Form(0.5),
    subject_scale: float = Form(1.0),
    no_bridges: bool = Form(False),
    include_cap: bool = Form(True),
    power_mode: Literal["wired", "battery_3aaa"] = Form("wired"),
    seam_stitch_px: int = Form(0),
    invert: bool = Form(False),
) -> dict[str, object]:
    suffix = Path(file.filename or "upload.png").suffix or ".png"
    try:
        sil_kwargs: dict[str, object] = {
            "ai_mode": ai_mode,
            "polarity": polarity,
            "threshold": threshold,
            "invert": invert,
            "lamp_center_x": lamp_center_x,
            "lamp_center_y": lamp_center_y,
            "subject_scale": subject_scale,
            "no_bridges": no_bridges,
            "seam_stitch_px": seam_stitch_px,
        }
        geo_kwargs: dict[str, object] = {
            "lamp_type": lamp_type,
            "assembly_mode": assembly_mode,
            "led_preset": led_preset,
            "wall_thickness_mm": wall_thickness_mm,
            "projection_width_mm": projection_width_mm,
            "wall_distance_mm": wall_distance_mm,
            "wall_sector_angle_deg": wall_sector_angle_deg,
            "wall_sector_center_deg": wall_sector_center_deg,
            "wall_sector_mapping": wall_sector_mapping,
            "repeat_count": repeat_count,
            "include_cap": include_cap,
            "power_mode": power_mode,
        }
        if lamp_type == "wall_hex":
            sil_kwargs["window_margin_ratio"] = 0.04
            sil_kwargs["canvas_resolution"] = 768
            sil_kwargs["simplify_tolerance_mm"] = 0.06
            box_h = 16.5 if power_mode == "battery_3aaa" else 0.0
            eff_height = total_height_mm if total_height_mm is not None else (76.0 + box_h)
            eff_led_z = (
                led_z_mm if led_z_mm is not None else max(32.0 + box_h, eff_height - 12.0)
            )
            geo_kwargs["total_height_mm"] = eff_height
            geo_kwargs["led_z_mm"] = eff_led_z
            geo_kwargs["inner_radius_mm"] = (
                inner_radius_mm if inner_radius_mm is not None else 34.0
            )
            geo_kwargs["bottom_collar_height_mm"] = 5.5 + box_h
            geo_kwargs["top_rim_height_mm"] = 6.0
            geo_kwargs["assembly_mode"] = "split-parts"
        elif lamp_type in ("wall_box", "wall_round"):
            sil_kwargs["window_margin_ratio"] = 0.04
            eff_height = total_height_mm if total_height_mm is not None else 46.0
            eff_led_z = led_z_mm if led_z_mm is not None else max(22.0, eff_height - 14.0)
            geo_kwargs["total_height_mm"] = eff_height
            geo_kwargs["led_z_mm"] = eff_led_z
            geo_kwargs["inner_radius_mm"] = inner_radius_mm if inner_radius_mm is not None else 32.0
            geo_kwargs["bottom_collar_height_mm"] = 10.0
            geo_kwargs["top_rim_height_mm"] = 6.0
        elif lamp_type == "wall_mount":
            eff_height = total_height_mm if total_height_mm is not None else 50.0
            eff_led_z = led_z_mm if led_z_mm is not None else max(30.0, eff_height - 16.0)
            geo_kwargs["total_height_mm"] = eff_height
            geo_kwargs["led_z_mm"] = eff_led_z
            geo_kwargs["bottom_collar_height_mm"] = 12.0
            geo_kwargs["top_rim_height_mm"] = 6.0
            if inner_radius_mm is not None:
                geo_kwargs["inner_radius_mm"] = inner_radius_mm
        else:
            if total_height_mm is not None:
                geo_kwargs["total_height_mm"] = total_height_mm
            if led_z_mm is not None:
                geo_kwargs["led_z_mm"] = led_z_mm
            if inner_radius_mm is not None:
                geo_kwargs["inner_radius_mm"] = inner_radius_mm

        cfg = PipelineConfig(
            silhouette=SilhouetteConfig(**sil_kwargs),
            geometry=LampGeometryConfig(**geo_kwargs),
        )
    except (ValidationError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with tempfile.TemporaryDirectory() as tmpdir:
        upload_path = Path(tmpdir) / f"input{suffix}"
        with upload_path.open("wb") as out:
            shutil.copyfileobj(file.file, out)
        try:
            artifacts = build_lamp(upload_path, cfg)
            _, report = export_run(artifacts, outputs_dir=OUTPUTS_DIR)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    run_id = str(report["run_id"])
    files = {
        key: f"/api/runs/{run_id}/files/{fname}"
        for key, fname in dict(report["files"]).items()
    }
    return {"run_id": run_id, "report": report, "files": files}


@app.get("/api/runs/{run_id}/files/{filename}")
def get_run_file(run_id: str, filename: str) -> FileResponse:
    base = (OUTPUTS_DIR / run_id).resolve()
    target = (base / filename).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Artifact file not found")
    return FileResponse(target)


@app.post("/api/runs/{run_id}/promote")
def promote(run_id: str, name: str | None = Query(default=None)) -> dict[str, object]:
    try:
        dest = promote_run(
            run_id,
            name=name,
            outputs_dir=OUTPUTS_DIR,
            production_dir=PRODUCTION_DIR,
        )
    except PromotionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"promoted_to": str(dest), "name": dest.name}
