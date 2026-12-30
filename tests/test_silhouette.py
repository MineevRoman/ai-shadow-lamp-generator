"""Tests for silhouette segmentation, BT.709 bypass, and 4-connected island bridging."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import label

from pipeline.config import PROJECT_ROOT, SilhouetteConfig
from pipeline.silhouette.connectivity import FOUR_CONN, repair_connectivity
from pipeline.silhouette.segmenter import bt709_luminance, extract_silhouette
from pipeline.silhouette.vectorizer import vectorize_cutouts

EXAMPLES = PROJECT_ROOT / "source" / "examples"


def test_bt709_luminance_weights() -> None:
    rgb = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    luma = bt709_luminance(rgb)
    assert luma[0, 1] > luma[0, 0] > luma[0, 2]
    assert pytest.approx(float(luma[0, 1]), abs=0.5) == 182.4
    assert pytest.approx(float(luma[0, 0]), abs=0.5) == 54.2
    assert pytest.approx(float(luma[0, 2]), abs=0.5) == 18.4


def test_binary_silhouette_bypasses_ai() -> None:
    cfg = SilhouetteConfig(ai_mode="auto", polarity="light_silhouette")
    res = extract_silhouette(EXAMPLES / "asymmetric_cat.png", cfg)
    assert not res.used_ai
    assert res.method == "threshold_bt709"
    assert res.solid_mask.shape == (512, 512)
    assert float(np.mean(res.solid_mask == 0)) > 0.05


def test_concentric_rings_chained_auto_bridging() -> None:
    cfg = SilhouetteConfig(ai_mode="never", polarity="light_silhouette", min_bridge_width_mm=1.4)
    res = extract_silhouette(EXAMPLES / "concentric_rings.png", cfg)
    wall_px_mm = (220.0 * (37.6 / 250.0)) / 512.0
    conn = repair_connectivity(
        res.solid_mask,
        wall_px_mm=wall_px_mm,
        min_bridge_width_mm=cfg.min_bridge_width_mm,
        min_feature_area_mm2=cfg.min_feature_area_mm2,
    )
    assert conn.initial_islands >= 2
    assert conn.bridges_added >= 2
    assert conn.remaining_islands == 0
    _, n_comp = label(conn.solid_mask == 1, structure=FOUR_CONN)
    assert n_comp == 1
    assert np.any(conn.bridges_mask == 1)

    polys = vectorize_cutouts(conn.cutout_mask, proj_width_mm=220.0, simplify_tolerance_wall_mm=0.8)
    assert len(polys) >= 1
    assert all(p.is_valid and p.area > 0 for p in polys)


def test_dark_shadow_polarity_bridges_subject_to_frame() -> None:
    cfg = SilhouetteConfig(ai_mode="never", polarity="dark_shadow", min_bridge_width_mm=1.4)
    res = extract_silhouette(EXAMPLES / "asymmetric_cat.png", cfg)
    wall_px_mm = (220.0 * (37.6 / 250.0)) / 512.0
    conn = repair_connectivity(res.solid_mask, wall_px_mm=wall_px_mm, min_bridge_width_mm=1.4)
    assert conn.initial_islands >= 1
    assert conn.bridges_added >= 1
    assert conn.remaining_islands == 0


def test_empty_image_raises_clear_error(tmp_path: Path) -> None:
    blank = tmp_path / "blank.png"
    Image.new("L", (256, 256), 255).save(blank)
    cfg = SilhouetteConfig(ai_mode="never")
    with pytest.raises(ValueError, match="subject covers"):
        extract_silhouette(blank, cfg)


def test_alpha_png_uses_alpha_channel(tmp_path: Path) -> None:
    rgba = np.zeros((256, 256, 4), dtype=np.uint8)
    rgba[60:200, 70:190] = (200, 120, 40, 255)
    img_path = tmp_path / "alpha_shape.png"
    Image.fromarray(rgba, mode="RGBA").save(img_path)

    cfg = SilhouetteConfig(ai_mode="auto")
    res = extract_silhouette(img_path, cfg)
    assert not res.used_ai
    assert res.method == "alpha_channel"


def test_radial_stroke_compensation_thickens_outer_more_than_inner() -> None:
    from pipeline.silhouette.connectivity import apply_radial_stroke_compensation

    mask = np.zeros((256, 256), dtype=np.uint8)
    # Two identical 2px horizontal strokes: one near center (r=16px), one near outer rim (r=108px)
    mask[128 - 16 : 128 - 14, 120:136] = 1
    mask[128 - 108 : 128 - 106, 120:136] = 1

    out = apply_radial_stroke_compensation(mask, wall_px_mm=0.2, radial_thicken_mm=1.6)
    inner_thickness = int(out[128 - 24 : 128 - 8, 128].sum())
    outer_thickness = int(out[128 - 118 : 128 - 96, 128].sum())

    assert inner_thickness == 2  # untouched inside r_norm <= 0.25
    assert outer_thickness > inner_thickness + 2  # progressively thickened near outer edge
