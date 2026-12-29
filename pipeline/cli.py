"""Command-line interface for ai-shadow-lamp-generator (alias: silhouette-forge)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import trimesh
import typer
import uvicorn
from PIL import Image

from pipeline.config import (
    OUTPUTS_DIR,
    PRODUCTION_DIR,
    LampGeometryConfig,
    PipelineConfig,
    SilhouetteConfig,
)
from pipeline.examples import generate_all_examples
from pipeline.export.promoter import PromotionError, promote_run
from pipeline.export.writers import export_run
from pipeline.geometry.builder import build_lamp
from pipeline.silhouette.connectivity import repair_connectivity
from pipeline.silhouette.segmenter import extract_silhouette
from pipeline.validation.mesh_checks import validate_mesh

app = typer.Typer(
    name="ai-shadow-lamp",
    help="Convert photos or silhouettes into watertight, 3D-printable shadow projection lamps.",
    no_args_is_help=True,
)


@app.command("examples")
def cmd_examples() -> None:
    """Generate deterministic reference images under source/examples/."""
    paths = generate_all_examples()
    for name, path in paths.items():
        typer.echo(f"{name}: {path}")


@app.command("extract")
def cmd_extract(
    image: Path = typer.Argument(..., exists=True, readable=True, help="Input photo or silhouette"),
    out_dir: Path = typer.Option(OUTPUTS_DIR / "extract", help="Directory to save extracted masks"),
    ai_mode: Literal["auto", "always", "never"] = typer.Option("auto"),
    polarity: Literal["light_silhouette", "dark_shadow"] = typer.Option("light_silhouette"),
    invert: bool = typer.Option(False),
    resolution: int = typer.Option(512, min=128, max=2048),
) -> None:
    """Extract a silhouette mask and repair floating islands without building 3D geometry."""
    sil_cfg = SilhouetteConfig(
        ai_mode=ai_mode,
        polarity=polarity,
        invert=invert,
        canvas_resolution=resolution,
    )
    seg = extract_silhouette(image, sil_cfg)
    geo = LampGeometryConfig()
    wall_px_mm = (geo.projection_width_mm * geo.wall_window_scale) / resolution
    conn = repair_connectivity(
        seg.solid_mask,
        wall_px_mm=wall_px_mm,
        min_bridge_width_mm=sil_cfg.min_bridge_width_mm,
        min_feature_area_mm2=sil_cfg.min_feature_area_mm2,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray((seg.solid_mask * 255).astype(np.uint8), mode="L").save(
        out_dir / "mask_raw.png"
    )
    Image.fromarray((conn.solid_mask * 255).astype(np.uint8), mode="L").save(
        out_dir / "mask_bridged.png"
    )
    typer.echo(
        json.dumps(
            {
                "method": seg.method,
                "used_ai": seg.used_ai,
                "initial_islands": conn.initial_islands,
                "bridges_added": conn.bridges_added,
                "remaining_islands": conn.remaining_islands,
                "out_dir": str(out_dir),
            },
            indent=2,
        )
    )


@app.command("build")
def cmd_build(
    image: Path = typer.Argument(..., exists=True, readable=True, help="Input photo or silhouette"),
    lamp_type: Literal["cylinder", "box", "wall_mount", "wall_box", "wall_round", "wall_hex"] = (
        typer.Option("cylinder")
    ),
    assembly_mode: Literal["split-parts", "single-body"] = typer.Option("split-parts"),
    polarity: Literal["light_silhouette", "dark_shadow"] = typer.Option("light_silhouette"),
    led_preset: str = typer.Option("led_tealight_38mm"),
    ai_mode: Literal["auto", "always", "never"] = typer.Option("auto"),
    wall_thickness_mm: float = typer.Option(1.6, min=1.2, max=5.0),
    projection_width_mm: float = typer.Option(220.0, min=40.0, max=1200.0),
    wall_distance_mm: float = typer.Option(250.0, min=80.0, max=1500.0),
    sector_angle_deg: float = typer.Option(
        360.0, min=20.0, max=360.0, help="Angular sector span for wall_mount (deg)"
    ),
    sector_center_deg: float = typer.Option(
        90.0, min=0.0, max=359.9, help="Angular sector center for wall_mount (90 = up)"
    ),
    sector_mapping: Literal["auto", "planar", "arc", "canvas"] = typer.Option(
        "auto", help="Picture mapping inside wall_mount sector"
    ),
    repeat_count: int = typer.Option(1, min=1, max=4),
    total_height_mm: float | None = typer.Option(None, min=45.0, max=250.0),
    led_z_mm: float | None = typer.Option(None, min=15.0, max=220.0),
    inner_radius_mm: float | None = typer.Option(None, min=22.0, max=120.0),
    lamp_center_x: float = typer.Option(0.5, min=0.05, max=0.95),
    lamp_center_y: float = typer.Option(0.5, min=0.05, max=0.95),
    subject_scale: float = typer.Option(1.0, min=0.35, max=2.0),
    no_bridges: bool = typer.Option(False, help="Drop detached islands instead of bridging"),
    no_cap: bool = typer.Option(False, help="Omit front decorative cap (wall_hex capless mode)"),
    power_mode: Literal["wired", "battery_3aaa"] = typer.Option(
        "wired", help="Power housing mode for wall_hex (wired or rear 3xAAA battery box)"
    ),
    seam_stitch_px: int = typer.Option(0, min=0, max=24, help="Stitch narrow gaps (px)"),
    invert: bool = typer.Option(False),
    run_id: str | None = typer.Option(None, help="Output folder name under outputs/"),
) -> None:
    """Run full pipeline: silhouette -> ray frustums -> CAD base -> validate -> export."""
    sil_kwargs: dict[str, object] = {
        "ai_mode": ai_mode,
        "polarity": polarity,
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
        "wall_sector_angle_deg": sector_angle_deg,
        "wall_sector_center_deg": sector_center_deg,
        "wall_sector_mapping": sector_mapping,
        "repeat_count": repeat_count,
        "include_cap": not no_cap,
        "power_mode": power_mode,
    }
    if lamp_type == "wall_hex":
        sil_kwargs["window_margin_ratio"] = 0.04
        sil_kwargs["canvas_resolution"] = 768
        sil_kwargs["simplify_tolerance_mm"] = 0.06
        box_h = 16.5 if power_mode == "battery_3aaa" else 0.0
        eff_h = total_height_mm if total_height_mm is not None else (76.0 + box_h)
        geo_kwargs["total_height_mm"] = eff_h
        geo_kwargs["led_z_mm"] = (
            led_z_mm if led_z_mm is not None else max(32.0 + box_h, eff_h - 12.0)
        )
        geo_kwargs["inner_radius_mm"] = inner_radius_mm if inner_radius_mm is not None else 34.0
        geo_kwargs["bottom_collar_height_mm"] = 5.5 + box_h
        geo_kwargs["top_rim_height_mm"] = 6.0
        geo_kwargs["assembly_mode"] = "split-parts"
    elif lamp_type in ("wall_box", "wall_round"):
        sil_kwargs["window_margin_ratio"] = 0.04
        eff_h = total_height_mm if total_height_mm is not None else 46.0
        geo_kwargs["total_height_mm"] = eff_h
        geo_kwargs["led_z_mm"] = led_z_mm if led_z_mm is not None else max(22.0, eff_h - 14.0)
        geo_kwargs["inner_radius_mm"] = inner_radius_mm if inner_radius_mm is not None else 32.0
        geo_kwargs["bottom_collar_height_mm"] = 10.0
        geo_kwargs["top_rim_height_mm"] = 6.0
    elif lamp_type == "wall_mount":
        eff_h = total_height_mm if total_height_mm is not None else 50.0
        geo_kwargs["total_height_mm"] = eff_h
        geo_kwargs["led_z_mm"] = led_z_mm if led_z_mm is not None else max(30.0, eff_h - 16.0)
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
    artifacts = build_lamp(image, cfg)
    run_dir, report = export_run(artifacts, run_id=run_id)
    typer.echo(
        json.dumps(
            {
                "run_id": report["run_id"],
                "run_dir": str(run_dir),
                "metrics": report["metrics"],
            },
            indent=2,
        )
    )


@app.command("validate")
def cmd_validate(
    stl_path: Path = typer.Argument(..., exists=True, readable=True, help="STL file to validate"),
) -> None:
    """Run watertightness, winding, volume, and single-component checks on an STL file."""
    mesh = trimesh.load_mesh(stl_path, file_type="stl")
    report = validate_mesh(mesh, name=stl_path.name, strict=False)
    typer.echo(json.dumps(report.to_dict(), indent=2))
    if not report.passed:
        raise typer.Exit(code=1)


@app.command("promote")
def cmd_promote(
    run_id: str = typer.Argument(..., help="Run ID located in outputs/<run_id>"),
    name: str | None = typer.Option(None, help="Target name under production/"),
) -> None:
    """Promote a validated run from outputs/ to production/."""
    try:
        dest = promote_run(
            run_id,
            name=name,
            outputs_dir=OUTPUTS_DIR,
            production_dir=PRODUCTION_DIR,
        )
    except PromotionError as exc:
        typer.echo(f"Promotion failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(f"Promoted '{run_id}' -> {dest}")


@app.command("serve")
def cmd_serve(
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000, min=1, max=65535),
) -> None:
    """Launch the local FastAPI web configurator and 3D STL previewer."""
    uvicorn.run("pipeline.web.app:app", host=host, port=port, reload=False)
