"""FastAPI server exposing silhouette generation, STL downloads, and promotion."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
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


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    lamp_type: Literal["cylinder", "box", "wall_mount"] = Form("cylinder"),
    assembly_mode: Literal["split-parts", "single-body"] = Form("split-parts"),
    polarity: Literal["light_silhouette", "dark_shadow"] = Form("light_silhouette"),
    led_preset: str = Form("led_tealight_38mm"),
    ai_mode: Literal["auto", "always", "never"] = Form("auto"),
    wall_thickness_mm: float = Form(1.6),
    projection_width_mm: float = Form(220.0),
    wall_distance_mm: float = Form(250.0),
    wall_sector_angle_deg: float = Form(360.0),
    wall_sector_center_deg: float = Form(90.0),
    wall_sector_mapping: Literal["auto", "planar", "arc", "canvas"] = Form("auto"),
    repeat_count: int = Form(1),
    invert: bool = Form(False),
) -> dict[str, object]:
    suffix = Path(file.filename or "upload.png").suffix or ".png"
    try:
        cfg = PipelineConfig(
            silhouette=SilhouetteConfig(
                ai_mode=ai_mode,
                polarity=polarity,
                invert=invert,
            ),
            geometry=LampGeometryConfig(
                lamp_type=lamp_type,
                assembly_mode=assembly_mode,
                led_preset=led_preset,
                wall_thickness_mm=wall_thickness_mm,
                projection_width_mm=projection_width_mm,
                wall_distance_mm=wall_distance_mm,
                wall_sector_angle_deg=wall_sector_angle_deg,
                wall_sector_center_deg=wall_sector_center_deg,
                wall_sector_mapping=wall_sector_mapping,
                repeat_count=repeat_count,
            ),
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
