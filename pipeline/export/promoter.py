"""Atomic promotion gate moving verified builds from outputs/ to production/."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from pipeline.config import OUTPUTS_DIR, PRODUCTION_DIR


class PromotionError(ValueError):
    """Raised when a run fails integrity, manifold, or optical promotion gates."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def promote_run(
    run_id: str,
    name: str | None = None,
    outputs_dir: Path = OUTPUTS_DIR,
    production_dir: Path = PRODUCTION_DIR,
) -> Path:
    """Verify a run's hashes, watertightness, connectivity, and IoU, then promote it."""
    run_dir = outputs_dir / run_id
    report_path = run_dir / "report.json"
    if not report_path.exists():
        raise PromotionError(f"Missing report.json for run '{run_id}' at {report_path}")

    report = json.loads(report_path.read_text(encoding="utf-8"))
    metrics = report.get("metrics", {})
    meshes = report.get("meshes", {})
    hashes = report.get("sha256", {})

    if not metrics.get("all_meshes_watertight", False):
        raise PromotionError(f"Run '{run_id}' rejected: not all meshes are watertight")

    for mesh_name, mesh_info in meshes.items():
        if not mesh_info.get("is_watertight", False):
            raise PromotionError(f"Run '{run_id}' rejected: mesh '{mesh_name}' is not watertight")
        if int(mesh_info.get("connected_components", 0)) != 1:
            raise PromotionError(
                f"Run '{run_id}' rejected: mesh '{mesh_name}' has "
                f"{mesh_info.get('connected_components')} components (expected 1)"
            )

    min_iou = float(metrics.get("min_stencil_iou", 0.92))
    stencil_iou = float(metrics.get("stencil_iou", 0.0))
    if stencil_iou < min_iou:
        raise PromotionError(
            f"Run '{run_id}' rejected: stencil_iou ({stencil_iou:.4f}) < required ({min_iou:.4f})"
        )

    # Verify SHA-256 checksums for every recorded artifact before copying.
    for filename, expected_hash in hashes.items():
        fpath = run_dir / filename
        if not fpath.exists():
            raise PromotionError(f"Run '{run_id}' rejected: missing file '{filename}'")
        actual_hash = _sha256_file(fpath)
        if actual_hash != expected_hash:
            raise PromotionError(
                f"Run '{run_id}' rejected: SHA-256 mismatch for '{filename}'"
            )

    target_name = name or run_id
    dest_dir = production_dir / target_name
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    deliverables = [
        "shade.stl",
        "base.stl",
        "cap.stl",
        "led_collar.stl",
        "led_glare_cap.stl",
        "battery_box.stl",
        "battery_cover.stl",
        "wire_spine.stl",
        "panel_1.stl",
        "panel_2.stl",
        "panel_3.stl",
        "panel_4.stl",
        "panel_5.stl",
        "panel_6.stl",
        "lamp_assembly.3mf",
        "shadow_preview.png",
        "shadow_preview_realistic.png",
        "mask_bridged.png",
        "unfolded_stencil.svg",
    ]
    if (run_dir / "lamp_single_body.stl").exists():
        deliverables.append("lamp_single_body.stl")

    copied: list[str] = []
    for fname in deliverables:
        src = run_dir / fname
        if src.exists():
            shutil.copy2(src, dest_dir / fname)
            copied.append(fname)

    manifest = {
        "name": target_name,
        "promoted_from_run_id": run_id,
        "promoted_at": datetime.now(tz=UTC).isoformat(),
        "deliverables": copied,
        "metrics": metrics,
        "sha256": {f: hashes[f] for f in copied if f in hashes},
    }
    (dest_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return dest_dir
