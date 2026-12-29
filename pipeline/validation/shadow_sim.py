"""Fast perspective rasterization shadow simulator (zero pyembree dependency)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np
import trimesh


@dataclass(slots=True)
class ShadowSimResult:
    """Simulated wall shadow buffer and optical accuracy metrics."""

    lit_mask: np.ndarray  # uint8 (N, N), 1 = lit, 0 = dark shadow
    stencil_iou: float
    target_iou: float
    mirrored_target_iou: float


def compute_iou(pred: np.ndarray, truth: np.ndarray, roi_mask: np.ndarray | None = None) -> float:
    """Compute binary Intersection-over-Union within an optional region-of-interest mask."""
    p = pred.astype(bool)
    t = truth.astype(bool)
    if roi_mask is not None:
        m = roi_mask.astype(bool)
        p = p & m
        t = t & m
    inter = int(np.sum(p & t))
    union = int(np.sum(p | t))
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter / union)


def _clip_polygon_y_min(poly: np.ndarray, y_min: float) -> np.ndarray:
    """Sutherland-Hodgman clip a 3D polygon against half-space Y >= y_min."""
    n = len(poly)
    if n == 0:
        return poly
    out: list[np.ndarray] = []
    prev = poly[-1]
    prev_in = prev[1] >= y_min
    for curr in poly:
        curr_in = curr[1] >= y_min
        if curr_in != prev_in:
            denom = curr[1] - prev[1]
            alpha = (y_min - prev[1]) / denom if abs(denom) > 1e-12 else 0.0
            inter = prev + alpha * (curr - prev)
            inter[1] = y_min
            out.append(inter)
        if curr_in:
            out.append(curr)
        prev = curr
        prev_in = curr_in
    if len(out) < 3:
        return np.empty((0, 3), dtype=np.float64)
    return np.vstack(out)


def _rasterize_from_point(
    triangles: np.ndarray,
    emitter_xyz: np.ndarray,
    led_z_mm: float,
    wall_distance_mm: float,
    proj_width_mm: float,
    resolution: int,
    clip_y_mm: float = 1.0,
    wall_mount: bool = False,
    supersample: int = 2,
) -> np.ndarray:
    """Rasterize lit (1) vs shadowed (0) wall pixels from a single 3D emitter point.

    When ``supersample == 2`` (default), rasterizes on a ``2 * resolution`` grid and
    samples at odd indices ``[1::2, 1::2]``. Index ``2*c + 1`` sits at
    ``(2*c + 1) / (2*N) - 0.5 == (c + 0.5) / N - 0.5``, which is the exact pixel-center
    inverse of ``vectorizer._pixel_ring_to_wall`` and eliminates the half-texel shift
    and 1x inclusive-edge shrinkage of ``cv2.fillConvexPoly`` on fine cutout strokes.
    """
    ss = max(1, int(supersample))
    work_res = resolution * ss
    # Start fully illuminated; project every blocking triangle ahead of emitter as dark (0).
    lit = np.ones((work_res, work_res), dtype=np.uint8)
    inv_w = work_res / proj_width_mm
    half = work_res / 2.0
    max_coord = 16000

    if wall_mount:
        # Project backward from L=(ex,ey,ez) onto mounting wall Z=0 along -Z.
        # Transform to depth-positive frame: depth = ez - z >= clip_y_mm.
        depth_tris = np.empty_like(triangles)
        depth_tris[..., 0] = triangles[..., 0] - emitter_xyz[0]
        depth_tris[..., 1] = emitter_xyz[2] - triangles[..., 2]  # depth toward wall Z=0
        depth_tris[..., 2] = triangles[..., 1] - emitter_xyz[1]
        rel_tris = depth_tris
        wall_rel_y = float(emitter_xyz[2])

        def _to_px(pts_rel: np.ndarray) -> np.ndarray:
            t = wall_rel_y / pts_rel[..., 1]
            x_w = float(emitter_xyz[0]) + t * pts_rel[..., 0]
            y_w = float(emitter_xyz[1]) + t * pts_rel[..., 2]
            # Exact inverse of WALL_MOUNT_E_U=+X, WALL_MOUNT_E_V=-Y
            u = x_w
            v = -y_w
            col = np.clip(np.rint(u * inv_w + half), -max_coord, max_coord).astype(np.int32)
            row = np.clip(np.rint(v * inv_w + half), -max_coord, max_coord).astype(np.int32)
            return np.stack([col, row], axis=-1)
    else:
        rel_tris = triangles - emitter_xyz[None, None, :]
        wall_rel_y = wall_distance_mm - float(emitter_xyz[1])

        def _to_px(pts_rel: np.ndarray) -> np.ndarray:
            t = wall_rel_y / pts_rel[..., 1]
            x_w = float(emitter_xyz[0]) + t * pts_rel[..., 0]
            z_w = float(emitter_xyz[2]) + t * pts_rel[..., 2]
            # Exact inverse of vectorizer.py: u = x_w (+X), v = led_z_mm - z_w (-Z)
            u = x_w
            v = led_z_mm - z_w
            col = np.clip(np.rint(u * inv_w + half), -max_coord, max_coord).astype(np.int32)
            row = np.clip(np.rint(v * inv_w + half), -max_coord, max_coord).astype(np.int32)
            return np.stack([col, row], axis=-1)

    y_vals = rel_tris[:, :, 1]
    any_front = np.any(y_vals >= clip_y_mm, axis=1)
    front_tris = rel_tris[any_front]
    if len(front_tris) == 0:
        return lit[ss // 2 :: ss, ss // 2 :: ss] if ss > 1 else lit

    all_front = np.all(front_tris[:, :, 1] >= clip_y_mm, axis=1)
    safe_tris = front_tris[all_front]
    straddle_tris = front_tris[~all_front]

    # IMPORTANT: Draw triangles individually so overlapping inner/outer shell faces
    # union to dark (0) instead of cancelling under OpenCV fillPoly's even-odd rule.
    if len(safe_tris) > 0:
        px_tris = _to_px(safe_tris)
        in_x = (px_tris[:, :, 0].max(axis=1) >= 0) & (px_tris[:, :, 0].min(axis=1) < work_res)
        in_y = (px_tris[:, :, 1].max(axis=1) >= 0) & (px_tris[:, :, 1].min(axis=1) < work_res)
        vis_tris = px_tris[in_x & in_y]
        for tri in vis_tris:
            cv2.fillConvexPoly(lit, tri, color=0)

    if len(straddle_tris) > 0:
        for tri in straddle_tris:
            clipped = _clip_polygon_y_min(tri, clip_y_mm)
            if len(clipped) >= 3:
                cv2.fillConvexPoly(lit, _to_px(clipped), color=0)

    return lit[ss // 2 :: ss, ss // 2 :: ss] if ss > 1 else lit


def _repeat_mask_around_center(mask: np.ndarray, repeat_count: int) -> np.ndarray:
    """Rotate-union a 2D wall-mount mask evenly around the image center."""
    if repeat_count <= 1:
        return mask
    h, w = mask.shape[:2]
    center = ((w - 1) / 2.0, (h - 1) / 2.0)
    out = mask.astype(bool).copy()
    src_u8 = mask.astype(np.uint8)
    for idx in range(1, repeat_count):
        angle_deg = 360.0 * idx / repeat_count
        mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        rot = cv2.warpAffine(src_u8, mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0)
        out |= rot > 0
    return out.astype(mask.dtype)


def simulate_wall_shadow(
    shade_mesh_world: trimesh.Trimesh,
    led_z_mm: float,
    wall_distance_mm: float,
    proj_width_mm: float,
    raw_solid_mask: np.ndarray,
    repaired_solid_mask: np.ndarray,
    window_mask: np.ndarray,
    polarity: str = "light_silhouette",
    wall_mount: bool = False,
    repeat_count: int = 1,
    extra_occluder_meshes: list[trimesh.Trimesh] | None = None,
) -> ShadowSimResult:
    """Project shade (and optional base/cap/arm) geometry onto wall plane and measure IoU."""
    resolution = repaired_solid_mask.shape[0]
    emitter = np.array([0.0, 0.0, led_z_mm], dtype=np.float64)
    tris = np.asarray(shade_mesh_world.triangles, dtype=np.float64)
    if extra_occluder_meshes:
        extra_tris = [
            np.asarray(m.triangles, dtype=np.float64)
            for m in extra_occluder_meshes
            if len(m.triangles) > 0
        ]
        if extra_tris:
            tris = np.concatenate([tris, *extra_tris], axis=0)
    lit_mask = _rasterize_from_point(
        triangles=tris,
        emitter_xyz=emitter,
        led_z_mm=led_z_mm,
        wall_distance_mm=wall_distance_mm,
        proj_width_mm=proj_width_mm,
        resolution=resolution,
        wall_mount=wall_mount,
    )
    eff_window = (
        _repeat_mask_around_center(window_mask, repeat_count)
        if (wall_mount and repeat_count > 1)
        else window_mask
    )
    if wall_mount:
        lit_mask = lit_mask.copy()
        lit_mask[~eff_window] = 0

    if polarity == "light_silhouette":
        sim_sig = lit_mask > 0
        stencil_sig = repaired_solid_mask == 0
        target_sig = raw_solid_mask == 0
        if wall_mount and repeat_count > 1:
            stencil_sig = _repeat_mask_around_center(stencil_sig, repeat_count)
            target_sig = _repeat_mask_around_center(target_sig, repeat_count)
        roi = None
    else:
        sim_sig = lit_mask == 0
        stencil_sig = repaired_solid_mask == 1
        target_sig = raw_solid_mask == 1
        if wall_mount and repeat_count > 1:
            # In dark_shadow, union open cutouts across repeats then invert
            stencil_sig = ~_repeat_mask_around_center(repaired_solid_mask == 0, repeat_count)
            target_sig = ~_repeat_mask_around_center(raw_solid_mask == 0, repeat_count)
        roi = eff_window

    stencil_iou = compute_iou(sim_sig, stencil_sig, roi_mask=roi)
    target_iou = compute_iou(sim_sig, target_sig, roi_mask=roi)
    mirrored_target_iou = compute_iou(sim_sig, np.fliplr(target_sig), roi_mask=roi)

    return ShadowSimResult(
        lit_mask=lit_mask,
        stencil_iou=round(stencil_iou, 4),
        target_iou=round(target_iou, 4),
        mirrored_target_iou=round(mirrored_target_iou, 4),
    )


def render_soft_shadow_preview(
    shade_mesh_world: trimesh.Trimesh,
    led_z_mm: float,
    wall_distance_mm: float,
    proj_width_mm: float,
    emitter_diameter_mm: float,
    resolution: int = 512,
    samples: int = 17,
    wall_mount: bool = False,
    window_mask: np.ndarray | None = None,
    repeat_count: int = 1,
    extra_occluder_meshes: list[trimesh.Trimesh] | None = None,
    physical_falloff: bool = False,
) -> np.ndarray:
    """Render a realistic warm-LED wall shadow preview modeling finite emitter penumbra."""
    triangles = np.asarray(shade_mesh_world.triangles, dtype=np.float64)
    if extra_occluder_meshes:
        extra_tris = [
            np.asarray(m.triangles, dtype=np.float64)
            for m in extra_occluder_meshes
            if len(m.triangles) > 0
        ]
        if extra_tris:
            triangles = np.concatenate([triangles, *extra_tris], axis=0)
    radius = emitter_diameter_mm / 2.0

    offsets: list[tuple[float, float]] = [(0.0, 0.0)]
    ring_count = max(0, samples - 1)
    for idx in range(ring_count):
        angle = 2.0 * math.pi * idx / ring_count
        offsets.append((radius * math.cos(angle), radius * math.sin(angle)))

    accum = np.zeros((resolution, resolution), dtype=np.float32)
    wm_resized: np.ndarray | None = None
    if wall_mount and window_mask is not None:
        eff_wm = (
            _repeat_mask_around_center(window_mask, repeat_count)
            if repeat_count > 1
            else window_mask
        )
        wm_resized = (
            eff_wm
            if eff_wm.shape[0] == resolution
            else cv2.resize(
                eff_wm.astype(np.uint8),
                (resolution, resolution),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )

    for da, db in offsets:
        emitter = (
            np.array([da, db, led_z_mm], dtype=np.float64)
            if wall_mount
            else np.array([da, 0.0, led_z_mm + db], dtype=np.float64)
        )
        frame = _rasterize_from_point(
            triangles=triangles,
            emitter_xyz=emitter,
            led_z_mm=led_z_mm,
            wall_distance_mm=wall_distance_mm,
            proj_width_mm=proj_width_mm,
            resolution=resolution,
            wall_mount=wall_mount,
        ).astype(np.float32)
        if wm_resized is not None:
            frame[~wm_resized] = 0.0
        accum += frame

    intensity = np.clip(accum / float(len(offsets)), 0.0, 1.0)
    if physical_falloff and wall_mount:
        # Realistic Lambertian + inverse-square wall irradiance falloff (tone-mapped for viewing)
        yy, xx = np.mgrid[:resolution, :resolution].astype(np.float32)
        half = (resolution - 1) / 2.0
        mm_per_px = float(proj_width_mm) / float(resolution)
        r_mm = np.hypot((xx - half) * mm_per_px, (yy - half) * mm_per_px)
        z_f = float(max(5.0, led_z_mm))
        dist = np.hypot(r_mm, z_f)
        cos_theta = z_f / dist
        # Normalized irradiance E ~ cos(theta) / dist^2, Reinhard-compressed for natural perception
        irr = (cos_theta * (z_f * z_f)) / (dist * dist)
        irr_norm = np.clip(irr / max(float(np.percentile(irr, 92)), 1e-6), 0.0, 2.5)
        tone = irr_norm / (0.35 + irr_norm)
        intensity = np.clip(intensity * (0.20 + 0.90 * tone), 0.0, 1.0)
    # Blend dark charcoal wall -> warm amber LED illumination.
    bg = np.array([18.0, 20.0, 26.0], dtype=np.float32)
    fg = np.array([255.0, 222.0, 162.0], dtype=np.float32)
    rgb = bg[None, None, :] + intensity[..., None] * (fg - bg)[None, None, :]
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
