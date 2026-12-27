"""Strict 2-manifold, connectivity, and DFM checks for printable meshes."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import trimesh


class MeshValidationError(ValueError):
    """Raised when a mesh violates watertightness, winding, or printability invariants."""


@dataclass(slots=True)
class MeshCheckReport:
    """Serialized summary of geometry validation checks for a single printable part."""

    name: str
    is_watertight: bool
    is_winding_consistent: bool
    volume_mm3: float
    surface_area_mm2: float
    connected_components: int
    euler_number: int
    vertex_count: int
    face_count: int
    degenerate_faces: int
    bbox_min_mm: list[float]
    bbox_max_mm: list[float]
    extents_mm: list[float]
    z_min_mm: float
    passed: bool
    errors: list[str]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_mesh(
    mesh: trimesh.Trimesh,
    name: str,
    require_z_grounded: bool = True,
    strict: bool = True,
) -> MeshCheckReport:
    """Validate watertightness, outward winding, positive volume, and single component."""
    errors: list[str] = []

    is_watertight = bool(mesh.is_watertight)
    if not is_watertight:
        errors.append(f"{name}: mesh is not watertight")

    is_winding_consistent = bool(mesh.is_winding_consistent)
    if not is_winding_consistent:
        errors.append(f"{name}: mesh winding is inconsistent")

    volume_mm3 = float(mesh.volume) if is_watertight else 0.0
    if is_watertight and volume_mm3 <= 0.0:
        errors.append(f"{name}: mesh volume must be > 0 (got {volume_mm3:.4f} mm^3)")

    components = len(mesh.split(only_watertight=False))
    if components != 1:
        errors.append(
            f"{name}: expected exactly 1 connected component, found {components}"
        )

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    degenerate_faces = int(np.sum(areas <= 1e-10))

    bounds = np.asarray(mesh.bounds, dtype=np.float64)
    z_min_mm = float(bounds[0, 2])
    if require_z_grounded and z_min_mm < -1e-2:
        errors.append(f"{name}: mesh dips below build plate Z=0 (z_min={z_min_mm:.4f} mm)")

    passed = len(errors) == 0
    report = MeshCheckReport(
        name=name,
        is_watertight=is_watertight,
        is_winding_consistent=is_winding_consistent,
        volume_mm3=round(volume_mm3, 3),
        surface_area_mm2=round(float(mesh.area), 3),
        connected_components=components,
        euler_number=int(mesh.euler_number),
        vertex_count=int(len(mesh.vertices)),
        face_count=int(len(mesh.faces)),
        degenerate_faces=degenerate_faces,
        bbox_min_mm=[round(float(v), 3) for v in bounds[0]],
        bbox_max_mm=[round(float(v), 3) for v in bounds[1]],
        extents_mm=[round(float(v), 3) for v in mesh.extents],
        z_min_mm=round(z_min_mm, 4),
        passed=passed,
        errors=errors,
    )

    if strict and not passed:
        raise MeshValidationError("; ".join(errors))

    return report
