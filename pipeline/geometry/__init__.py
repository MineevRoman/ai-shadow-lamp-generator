"""3D optical geometry, manifold booleans, shade builders, and build123d LED base."""

from pipeline.geometry.builder import BuildArtifacts, build_lamp
from pipeline.geometry.enclosure import build_led_base, build_wall_mount_base
from pipeline.geometry.manifold_ops import boolean_subtract_many, boolean_union_many
from pipeline.geometry.optics import (
    build_ray_frustum_mesh,
    build_wall_mount_frustum_mesh,
    compute_penumbra_mm,
)
from pipeline.geometry.shade_wall_mount import build_wall_mount_shade

__all__ = [
    "BuildArtifacts",
    "boolean_subtract_many",
    "boolean_union_many",
    "build_lamp",
    "build_led_base",
    "build_ray_frustum_mesh",
    "build_wall_mount_base",
    "build_wall_mount_frustum_mesh",
    "build_wall_mount_shade",
    "compute_penumbra_mm",
]
