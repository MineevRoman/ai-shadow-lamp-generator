"""Mesh topology checks and perspective shadow projection validation."""

from pipeline.validation.mesh_checks import (
    MeshCheckReport,
    MeshValidationError,
    validate_mesh,
)
from pipeline.validation.shadow_sim import (
    ShadowSimResult,
    compute_iou,
    render_soft_shadow_preview,
    simulate_wall_shadow,
)

__all__ = [
    "MeshCheckReport",
    "MeshValidationError",
    "ShadowSimResult",
    "compute_iou",
    "render_soft_shadow_preview",
    "simulate_wall_shadow",
    "validate_mesh",
]
