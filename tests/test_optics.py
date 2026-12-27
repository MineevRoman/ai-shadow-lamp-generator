"""Tests for ray-frustum topology, penumbra calculation, and config bounds."""

from __future__ import annotations

import numpy as np
import pytest
from pydantic import ValidationError
from shapely.geometry import Polygon

from pipeline.config import LampGeometryConfig
from pipeline.geometry.optics import build_ray_frustum_mesh, compute_penumbra_mm


def test_penumbra_formula() -> None:
    # 8 mm emitter, wall radius 40 mm, screen 240 mm -> blur = 8 * (200 / 40) = 40 mm
    assert pytest.approx(compute_penumbra_mm(8.0, 40.0, 240.0), abs=1e-6) == 40.0
    with pytest.raises(ValueError):
        compute_penumbra_mm(8.0, 0.0, 200.0)
    with pytest.raises(ValueError):
        compute_penumbra_mm(8.0, 100.0, 80.0)


def test_ray_frustum_with_hole_is_watertight_and_positive_volume() -> None:
    # Outer square with an interior square hole
    poly = Polygon(
        shell=[(-40.0, -40.0), (40.0, -40.0), (40.0, 40.0), (-40.0, 40.0)],
        holes=[[(-15.0, -15.0), (15.0, -15.0), (15.0, 15.0), (-15.0, 15.0)]],
    )
    frustum = build_ray_frustum_mesh(
        poly=poly,
        led_z_mm=52.0,
        wall_distance_mm=250.0,
        inner_radius_mm=36.0,
        max_wall_radius_mm=37.6,
    )
    assert frustum.is_watertight
    assert frustum.is_winding_consistent
    assert frustum.volume > 0.0
    # Near cap lies well inside the cavity; far cap clears the outer lamp radius.
    assert float(frustum.bounds[0, 1]) < 0.4 * 36.0
    assert float(frustum.bounds[1, 1]) > 2.0 * 37.6
    # Verify centered vertically on led_z_mm
    z_mid = float(np.mean(frustum.bounds[:, 2]))
    assert pytest.approx(z_mid, abs=0.5) == 52.0


def test_config_rejects_excessive_wall_thickness_and_span() -> None:
    with pytest.raises(ValidationError):
        LampGeometryConfig(wall_thickness_mm=0.5)
    with pytest.raises(ValidationError):
        LampGeometryConfig(projection_width_mm=900.0, wall_distance_mm=150.0)
    with pytest.raises(ValidationError):
        LampGeometryConfig(led_z_mm=5.0)
