"""Robust 2-manifold boolean wrappers backed by manifold3d."""

from __future__ import annotations

import math

import manifold3d as m3d
import numpy as np
import trimesh


def trimesh_to_manifold(mesh: trimesh.Trimesh) -> m3d.Manifold:
    """Convert a watertight Trimesh to a manifold3d.Manifold instance."""
    clean = mesh.copy()
    clean.merge_vertices()
    if clean.volume < 0.0:
        clean.invert()

    verts = np.ascontiguousarray(clean.vertices, dtype=np.float32)
    faces = np.ascontiguousarray(clean.faces, dtype=np.uint32)
    m_mesh = m3d.Mesh(vert_properties=verts, tri_verts=faces)
    m_mesh.merge()
    manifold = m3d.Manifold(m_mesh)
    if manifold.is_empty():
        raise ValueError("Converted manifold is empty (input mesh may be invalid)")
    return manifold


def manifold_to_trimesh(manifold: m3d.Manifold) -> trimesh.Trimesh:
    """Convert a manifold3d.Manifold back to a processed Trimesh."""
    out = manifold.to_mesh()
    verts = np.asarray(out.vert_properties, dtype=np.float64)[:, :3]
    faces = np.asarray(out.tri_verts, dtype=np.int64)
    if len(verts) == 0 or len(faces) == 0:
        raise ValueError("Boolean result produced an empty mesh")
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if mesh.volume < 0.0:
        mesh.invert()
    return mesh


def boolean_subtract_many(
    shell: trimesh.Trimesh,
    cutters: list[trimesh.Trimesh],
    repeat_count: int = 1,
) -> trimesh.Trimesh:
    """Subtract a list of watertight cutter meshes (optionally repeated around Z)."""
    shell_m = trimesh_to_manifold(shell)
    if not cutters:
        return manifold_to_trimesh(shell_m)

    base_cutters = [trimesh_to_manifold(c) for c in cutters]
    all_cutters: list[m3d.Manifold] = []

    if repeat_count <= 1:
        all_cutters = base_cutters
    else:
        base_union = m3d.Manifold.batch_boolean(base_cutters, m3d.OpType.Add)
        for idx in range(repeat_count):
            angle_deg = idx * (360.0 / repeat_count)
            if math.isclose(angle_deg, 0.0):
                all_cutters.append(base_union)
            else:
                all_cutters.append(base_union.rotate([0.0, 0.0, angle_deg]))

    cutter_union = (
        all_cutters[0]
        if len(all_cutters) == 1
        else m3d.Manifold.batch_boolean(all_cutters, m3d.OpType.Add)
    )
    result = shell_m - cutter_union
    return manifold_to_trimesh(result)


def boolean_union_many(meshes: list[trimesh.Trimesh]) -> trimesh.Trimesh:
    """Union multiple watertight meshes into a single clean 2-manifold mesh."""
    if not meshes:
        raise ValueError("boolean_union_many requires at least one mesh")
    manifolds = [trimesh_to_manifold(m) for m in meshes]
    if len(manifolds) == 1:
        return manifold_to_trimesh(manifolds[0])
    result = m3d.Manifold.batch_boolean(manifolds, m3d.OpType.Add)
    return manifold_to_trimesh(result)
