"""Optical math and watertight truncated 3D ray-frustum construction."""

from __future__ import annotations

import manifold3d as m3d
import numpy as np
import trimesh
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

WALL_E_U = np.array([1.0, 0.0, 0.0], dtype=np.float64)
WALL_E_V = np.array([0.0, 0.0, -1.0], dtype=np.float64)
WALL_NORMAL = np.array([0.0, 1.0, 0.0], dtype=np.float64)  # e_u x e_v = +Y

WALL_MOUNT_E_U = np.array([1.0, 0.0, 0.0], dtype=np.float64)
WALL_MOUNT_E_V = np.array([0.0, -1.0, 0.0], dtype=np.float64)  # e_u x e_v = -Z (toward Z=0 wall)


def compute_penumbra_mm(
    emitter_diameter_mm: float,
    wall_radius_mm: float,
    wall_distance_mm: float,
) -> float:
    """Compute geometric penumbra blur width on the projection wall (in mm)."""
    if wall_radius_mm <= 0.0:
        raise ValueError("wall_radius_mm must be positive")
    if wall_distance_mm <= wall_radius_mm:
        raise ValueError("wall_distance_mm must exceed wall_radius_mm")
    return float(emitter_diameter_mm * (wall_distance_mm - wall_radius_mm) / wall_radius_mm)


def build_ray_frustum_mesh(
    poly: Polygon,
    led_z_mm: float,
    wall_distance_mm: float,
    inner_radius_mm: float,
    max_wall_radius_mm: float,
) -> trimesh.Trimesh:
    """Construct a closed, outward-oriented truncated ray frustum for a 2D wall polygon.

    Rays originate from L = (0, 0, led_z_mm) and pass through wall plane Y = wall_distance_mm.
    Near cap lies deep inside the hollow lamp cavity (Y <= 0.35 * inner_radius_mm); far cap
    extends cleanly past the outer lamp surface (Y >= 2.2 * max_wall_radius_mm). Using a
    truncated frustum avoids sharing a non-manifold apex vertex across multiple cutouts.
    """
    if not poly.is_valid or poly.area <= 1e-4:
        raise ValueError("Cannot build frustum from invalid or zero-area polygon")

    oriented = orient(poly, sign=1.0)
    rings = [np.asarray(oriented.exterior.coords[:-1], dtype=np.float64)]
    for interior in oriented.interiors:
        rings.append(np.asarray(interior.coords[:-1], dtype=np.float64))

    cross_section = m3d.CrossSection(rings)
    if cross_section.is_empty():
        raise ValueError("Polygon cross-section is empty after orientation")

    prism = m3d.Manifold.extrude(cross_section, height=1.0)

    origin_wall = np.array([0.0, wall_distance_mm, led_z_mm], dtype=np.float64)
    light_pos = np.array([0.0, 0.0, led_z_mm], dtype=np.float64)
    s_near = (0.35 * inner_radius_mm) / wall_distance_mm
    s_far = (2.2 * max_wall_radius_mm) / wall_distance_mm
    if s_near <= 0.0 or s_far <= s_near:
        raise ValueError("Invalid frustum ray scales")

    def _warp_to_frustum(pts: np.ndarray) -> np.ndarray:
        u = pts[:, 0:1]
        v = pts[:, 1:2]
        t = pts[:, 2:3]  # 0 at near cap, 1 at far cap
        wall_pts = (
            origin_wall[None, :]
            + u * WALL_E_U[None, :]
            + v * WALL_E_V[None, :]
        )
        s = s_near + t * (s_far - s_near)
        return light_pos[None, :] + s * (wall_pts - light_pos[None, :])

    frustum_m = prism.warp_batch(_warp_to_frustum)
    out = frustum_m.to_mesh()
    verts = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(out.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("Generated ray frustum mesh is empty")

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.volume < 0.0:
        mesh.invert()

    if not mesh.is_watertight:
        raise RuntimeError("Generated ray frustum mesh is not watertight")
    if mesh.volume <= 0.0:
        raise RuntimeError("Generated ray frustum mesh has non-positive volume")

    return mesh


def build_wall_mount_frustum_mesh(
    poly: Polygon,
    led_z_mm: float,
    inner_radius_mm: float,
    outer_radius_mm: float,
    min_halo_radius_mm: float,
    max_halo_radius_mm: float,
) -> trimesh.Trimesh:
    """Construct a closed 3D ray frustum projecting from L=(0,0,led_z) onto wall Z=0."""
    if not poly.is_valid or poly.area <= 1e-4:
        raise ValueError("Cannot build wall-mount frustum from invalid or zero-area polygon")

    oriented = orient(poly, sign=1.0)
    rings = [np.asarray(oriented.exterior.coords[:-1], dtype=np.float64)]
    for interior in oriented.interiors:
        rings.append(np.asarray(interior.coords[:-1], dtype=np.float64))

    cross_section = m3d.CrossSection(rings)
    if cross_section.is_empty():
        raise ValueError("Wall-mount polygon cross-section is empty after orientation")

    prism = m3d.Manifold.extrude(cross_section, height=1.0)
    origin_wall = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    light_pos = np.array([0.0, 0.0, led_z_mm], dtype=np.float64)

    s_near = (0.35 * inner_radius_mm) / max(1.0, max_halo_radius_mm)
    s_far = max(1.05, (1.45 * outer_radius_mm) / max(1.0, min_halo_radius_mm))
    if s_near <= 0.0 or s_far <= s_near:
        raise ValueError("Invalid wall-mount frustum ray scales")

    def _warp_to_frustum(pts: np.ndarray) -> np.ndarray:
        u = pts[:, 0:1]
        v = pts[:, 1:2]
        t = pts[:, 2:3]
        wall_pts = (
            origin_wall[None, :]
            + u * WALL_MOUNT_E_U[None, :]
            + v * WALL_MOUNT_E_V[None, :]
        )
        s = s_near + t * (s_far - s_near)
        return light_pos[None, :] + s * (wall_pts - light_pos[None, :])

    frustum_m = prism.warp_batch(_warp_to_frustum)
    out = frustum_m.to_mesh()
    verts = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(out.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise RuntimeError("Generated wall-mount ray frustum mesh is empty")

    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.volume < 0.0:
        mesh.invert()

    if not mesh.is_watertight:
        raise RuntimeError("Generated wall-mount ray frustum mesh is not watertight")
    if mesh.volume <= 0.0:
        raise RuntimeError("Generated wall-mount ray frustum mesh has non-positive volume")

    return mesh
