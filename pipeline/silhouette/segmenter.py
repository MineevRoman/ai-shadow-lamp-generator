"""Image loading, BT.709 threshold bypass, and optional ONNX/rembg segmentation."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps

from pipeline.config import MODELS_CACHE_DIR, SilhouetteConfig


@dataclass(slots=True)
class SegmentationResult:
    """Result of transforming an input image into a framed binary stencil mask."""

    subject_mask: np.ndarray  # bool (N, N), True = foreground subject
    solid_mask: np.ndarray  # uint8 (N, N), 1 = opaque plastic, 0 = cutout
    window_mask: np.ndarray  # bool (N, N), True = active optical window
    canvas_rgb: np.ndarray  # uint8 (N, N, 3)
    used_ai: bool
    method: str


def bt709_luminance(rgb: np.ndarray) -> np.ndarray:
    """Compute sRGB ITU-R BT.709 luminance in [0, 255]."""
    arr = rgb.astype(np.float32)
    return 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]


def _fit_to_square_rgb(image: Image.Image, size: int) -> np.ndarray:
    """Resize preserving aspect ratio onto a white square RGB canvas."""
    rgb = image.convert("RGB")
    rgb.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    offset = ((size - rgb.width) // 2, (size - rgb.height) // 2)
    canvas.paste(rgb, offset)
    return np.asarray(canvas, dtype=np.uint8)


def _run_rembg(image: Image.Image, model_name: str) -> np.ndarray:
    """Run local ONNX background removal via rembg and return foreground alpha."""
    MODELS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("U2NET_HOME", str(MODELS_CACHE_DIR))
    import rembg  # Lazy import to avoid overhead on pure silhouettes

    session = rembg.new_session(model_name)
    rgba = rembg.remove(image.convert("RGBA"), session=session)
    return np.asarray(rgba, dtype=np.uint8)[..., 3]


def _fit_subject_in_window(subject_mask: np.ndarray, margin_ratio: float) -> tuple[np.ndarray, int]:
    """Scale and center the subject bounding box inside the optical window."""
    size = subject_mask.shape[0]
    margin_px = max(3, int(round(size * margin_ratio)))
    inner_size = size - 2 * margin_px
    ys, xs = np.where(subject_mask)
    if ys.size == 0:
        raise ValueError(
            "No foreground subject detected in the image. "
            "Try adjusting threshold, invert, or ai_mode."
        )

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = subject_mask[y0:y1, x0:x1].astype(np.uint8) * 255

    crop_h, crop_w = crop.shape
    scale = min(inner_size / crop_w, inner_size / crop_h)
    new_w = max(1, int(round(crop_w * scale)))
    new_h = max(1, int(round(crop_h * scale)))

    resized = Image.fromarray(crop, mode="L").resize((new_w, new_h), Image.Resampling.NEAREST)
    framed = Image.new("L", (size, size), 0)
    paste_x = margin_px + (inner_size - new_w) // 2
    paste_y = margin_px + (inner_size - new_h) // 2
    framed.paste(resized, (paste_x, paste_y))
    return np.asarray(framed, dtype=np.uint8) > 127, margin_px


def _fit_subject_in_sector(
    subject_raw: np.ndarray,
    window_mask: np.ndarray,
    r_inner_px: float,
    r_outer_px: float,
    sector_angle_deg: float,
    sector_center_deg: float,
    sector_mapping: Literal["planar", "arc"],
    polarity: str,
) -> np.ndarray:
    """Place a cropped foreground subject inside an annular angular wall sector."""
    size = subject_raw.shape[0]
    ys, xs = np.where(subject_raw)
    if ys.size == 0:
        raise ValueError(
            "No foreground subject detected in the image. "
            "Try adjusting threshold, invert, or ai_mode."
        )

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = subject_raw[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape

    center = (size - 1) / 2.0
    theta0 = math.radians(sector_center_deg)
    half_span = math.pi if sector_angle_deg >= 359.5 else math.radians(sector_angle_deg) / 2.0

    if polarity == "dark_shadow":
        pad_r = max(4.0, 0.05 * (r_outer_px - r_inner_px))
        pad_a = min(0.05, 0.12 * half_span) if sector_angle_deg < 359.5 else 0.0
    else:
        pad_r = 2.0
        pad_a = min(0.01, 0.03 * half_span) if sector_angle_deg < 359.5 else 0.0

    r_in_fit = r_inner_px + pad_r
    r_out_fit = r_outer_px - pad_r
    a_fit = math.pi if sector_angle_deg >= 359.5 else max(0.03, half_span - pad_a)
    if r_out_fit <= r_in_fit + 8.0:
        raise ValueError("Wall-mount sector radial span is too narrow to fit the subject")

    if sector_mapping == "planar":
        # Sample 36 perimeter points around an upright rectangle centered along theta0.
        t_vals = np.linspace(-0.5, 0.5, 10)
        rel_x = np.concatenate([t_vals, np.full(8, 0.5), t_vals[::-1], np.full(8, -0.5)])
        rel_y = np.concatenate(
            [
                np.full(10, -0.5),
                np.linspace(-0.5, 0.5, 10)[1:-1],
                np.full(10, 0.5),
                np.linspace(0.5, -0.5, 10)[1:-1],
            ]
        )

        ux = math.cos(theta0)
        uy = math.sin(theta0)
        max_s = (r_out_fit - r_in_fit) / max(1.0, min(crop_w, crop_h)) * 2.5

        def _fits(xc: float, yc: float, s: float) -> bool:
            px = xc + rel_x * (s * crop_w)
            py = yc + rel_y * (s * crop_h)
            rr = np.hypot(px, py)
            if np.any(rr < r_in_fit) or np.any(rr > r_out_fit):
                return False
            ang = np.arctan2(py, px)
            delta = (ang - theta0 + math.pi) % (2.0 * math.pi) - math.pi
            return bool(np.all(np.abs(delta) <= a_fit))

        best_s = 0.0
        best_xc = 0.0
        best_yc = 0.0
        for d in np.linspace(r_in_fit, r_out_fit, 180):
            xc = float(d) * ux
            yc = float(d) * uy
            if not _fits(xc, yc, max(best_s, 1e-4)):
                continue
            lo = best_s
            hi = max_s
            for _ in range(22):
                mid = 0.5 * (lo + hi)
                if _fits(xc, yc, mid):
                    lo = mid
                else:
                    hi = mid
            if lo > best_s:
                best_s = lo
                best_xc = xc
                best_yc = yc

        if best_s * min(crop_w, crop_h) < 8.0:
            raise ValueError(
                "Subject cannot fit cleanly inside the requested planar wall sector; "
                "increase wall_sector_angle_deg or projection_width_mm, or use 'arc'."
            )

        new_w = max(1, int(round(crop_w * best_s)))
        new_h = max(1, int(round(crop_h * best_s)))
        resized = (
            Image.fromarray(crop.astype(np.uint8) * 255, mode="L").resize(
                (new_w, new_h), Image.Resampling.NEAREST
            )
        )
        arr_resized = np.asarray(resized, dtype=np.uint8) > 127
        paste_x = int(round(center + best_xc - new_w / 2.0))
        paste_y = int(round(center - best_yc - new_h / 2.0))

        subject_mask = np.zeros((size, size), dtype=bool)
        dst_x0 = max(0, paste_x)
        dst_y0 = max(0, paste_y)
        dst_x1 = min(size, paste_x + new_w)
        dst_y1 = min(size, paste_y + new_h)
        src_x0 = dst_x0 - paste_x
        src_y0 = dst_y0 - paste_y
        subject_mask[dst_y0:dst_y1, dst_x0:dst_x1] = arr_resized[
            src_y0 : src_y0 + (dst_y1 - dst_y0),
            src_x0 : src_x0 + (dst_x1 - dst_x0),
        ]
        return subject_mask & window_mask

    # Polar fan / arch mapping across sector_angle_deg
    yy, xx = np.ogrid[:size, :size]
    x_px = xx - center
    y_px = center - yy
    dist_px = np.hypot(x_px, y_px)
    ang = np.arctan2(y_px, x_px)
    signed_ang = (ang - theta0 + math.pi) % (2.0 * math.pi) - math.pi
    fit_mask = (dist_px >= r_in_fit) & (dist_px <= r_out_fit) & (np.abs(signed_ang) <= a_fit)

    # Anti-mirror-flip: +a_fit (left on wall) -> col 0; outer arc -> row 0 (top of picture)
    u_norm = 0.5 - signed_ang[fit_mask] / (2.0 * a_fit)
    v_norm = (r_out_fit - dist_px[fit_mask]) / max(1.0, r_out_fit - r_in_fit)
    src_col = np.clip(np.rint(u_norm * (crop_w - 1)), 0, crop_w - 1).astype(np.int64)
    src_row = np.clip(np.rint(v_norm * (crop_h - 1)), 0, crop_h - 1).astype(np.int64)

    subject_mask = np.zeros((size, size), dtype=bool)
    subject_mask[fit_mask] = crop[src_row, src_col]
    return subject_mask & window_mask


def extract_silhouette(
    image_path: Path | str,
    cfg: SilhouetteConfig,
    inner_hole_ratio: float = 0.0,
    inner_rect_ratio: tuple[float, float] | None = None,
    sector_angle_deg: float = 360.0,
    sector_center_deg: float = 90.0,
    sector_mapping: Literal["planar", "arc", "canvas"] = "canvas",
    open_crown: bool = False,
) -> SegmentationResult:
    """Load an image and produce a framed binary silhouette and initial solid mask."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")

    with Image.open(path) as raw_img:
        img = ImageOps.exif_transpose(raw_img)
        size = cfg.canvas_resolution
        has_alpha = img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        )

        used_ai = False
        method = "threshold_bt709"

        if has_alpha and cfg.ai_mode != "always":
            rgba = img.convert("RGBA")
            rgba.thumbnail((size, size), Image.Resampling.LANCZOS)
            canvas_rgba = Image.new("RGBA", (size, size), (255, 255, 255, 0))
            offset = ((size - rgba.width) // 2, (size - rgba.height) // 2)
            canvas_rgba.paste(rgba, offset)
            arr_rgba = np.asarray(canvas_rgba, dtype=np.uint8)
            alpha = arr_rgba[..., 3]
            transparent_frac = float(np.mean(alpha < 128))
            if 0.05 < transparent_frac < 0.95:
                subject_raw = alpha >= cfg.threshold
                canvas_rgb = arr_rgba[..., :3]
                method = "alpha_channel"
            else:
                canvas_rgb = _fit_to_square_rgb(img, size)
                luma = bt709_luminance(canvas_rgb)
                subject_raw = luma < cfg.threshold
        else:
            canvas_rgb = _fit_to_square_rgb(img, size)
            luma = bt709_luminance(canvas_rgb)
            bimodal_frac = float(np.mean((luma <= 45.0) | (luma >= 210.0)))

            if cfg.ai_mode == "always" or (cfg.ai_mode == "auto" and bimodal_frac < 0.85):
                alpha = _run_rembg(Image.fromarray(canvas_rgb, mode="RGB"), cfg.ai_model)
                subject_raw = alpha >= cfg.threshold
                used_ai = True
                method = f"rembg_{cfg.ai_model}"
            else:
                subject_raw = luma < cfg.threshold
                method = "threshold_bt709"

    if cfg.invert:
        subject_raw = ~subject_raw

    subject_frac = float(np.mean(subject_raw))
    if subject_frac < 0.005 or subject_frac > 0.98:
        raise ValueError(
            f"Extracted subject covers {subject_frac * 100:.2f}% of canvas "
            "(expected between 0.5% and 98%). Try adjusting threshold or invert."
        )

    margin_px = max(3, int(round(size * cfg.window_margin_ratio)))
    if inner_rect_ratio is not None:
        yy, xx = np.ogrid[:size, :size]
        center = (size - 1) / 2.0
        x_px = np.abs(xx - center)
        y_px = np.abs(center - yy)
        rx_px = size * 0.5 * inner_rect_ratio[0]
        ry_px = size * 0.5 * inner_rect_ratio[1]
        in_inner_box = (x_px <= rx_px) & (y_px <= ry_px)
        if open_crown:
            window_mask = ~in_inner_box
        else:
            in_outer = np.zeros((size, size), dtype=bool)
            in_outer[margin_px : size - margin_px, margin_px : size - margin_px] = True
            window_mask = in_outer & (~in_inner_box)
        r_outer_px = 0.0
        r_inner_px = 0.0
    elif inner_hole_ratio > 0.0:
        yy, xx = np.ogrid[:size, :size]
        center = (size - 1) / 2.0
        x_px = xx - center
        y_px = center - yy
        dist_px = np.hypot(x_px, y_px)
        r_outer_px = size * (0.5 - cfg.window_margin_ratio)
        r_inner_px = size * 0.5 * inner_hole_ratio
        if open_crown:
            window_mask = dist_px >= r_inner_px
        else:
            if sector_angle_deg >= 359.5:
                ang_ok = np.ones((size, size), dtype=bool)
            else:
                theta0 = math.radians(sector_center_deg)
                signed_ang = (
                    (np.arctan2(y_px, x_px) - theta0 + math.pi) % (2.0 * math.pi) - math.pi
                )
                ang_ok = np.abs(signed_ang) <= math.radians(sector_angle_deg) / 2.0
            window_mask = (dist_px >= r_inner_px) & (dist_px <= r_outer_px) & ang_ok
    else:
        r_outer_px = 0.0
        r_inner_px = 0.0
        window_mask = np.zeros((size, size), dtype=bool)
        window_mask[margin_px : size - margin_px, margin_px : size - margin_px] = True

    if inner_hole_ratio > 0.0 and sector_mapping in ("planar", "arc"):
        subject_mask = _fit_subject_in_sector(
            subject_raw=subject_raw,
            window_mask=window_mask,
            r_inner_px=r_inner_px,
            r_outer_px=r_outer_px,
            sector_angle_deg=sector_angle_deg,
            sector_center_deg=sector_center_deg,
            sector_mapping=sector_mapping,
            polarity=cfg.polarity,
        )
    else:
        subject_margin = (
            min(0.35, cfg.window_margin_ratio + 0.05)
            if (cfg.polarity == "dark_shadow" and inner_rect_ratio is None)
            else cfg.window_margin_ratio
        )
        has_custom_placement = (
            abs(cfg.lamp_center_x - 0.5) > 1e-4
            or abs(cfg.lamp_center_y - 0.5) > 1e-4
            or abs(cfg.subject_scale - 1.0) > 1e-4
        )
        if has_custom_placement:
            # Place (lamp_center_x, lamp_center_y) at canvas center (size/2, size/2)
            base_w = max(1, int(round(size * (1.0 - 2.0 * subject_margin) * cfg.subject_scale)))
            resized = (
                Image.fromarray(subject_raw.astype(np.uint8) * 255, mode="L").resize(
                    (base_w, base_w), Image.Resampling.NEAREST
                )
            )
            arr_res = np.asarray(resized, dtype=np.uint8) > 127
            cx_src = int(round(cfg.lamp_center_x * base_w))
            cy_src = int(round(cfg.lamp_center_y * base_w))
            ox = (size // 2) - cx_src
            oy = (size // 2) - cy_src
            subject_mask = np.zeros((size, size), dtype=bool)
            dx0 = max(0, ox)
            dy0 = max(0, oy)
            dx1 = min(size, ox + base_w)
            dy1 = min(size, oy + base_w)
            sx0 = dx0 - ox
            sy0 = dy0 - oy
            if dx1 > dx0 and dy1 > dy0:
                subject_mask[dy0:dy1, dx0:dx1] = arr_res[
                    sy0 : sy0 + (dy1 - dy0),
                    sx0 : sx0 + (dx1 - dx0),
                ]
        else:
            subject_mask, _ = _fit_subject_in_window(subject_raw, subject_margin)

    if cfg.polarity == "light_silhouette":
        # Subject becomes open cutout (0); surrounding wall stays solid plastic (1).
        solid_mask = (~subject_mask).astype(np.uint8)
        solid_mask[~window_mask] = 1
    else:
        # Subject stays opaque plastic (1) inside an open window (0) framed by solid margin (1).
        solid_mask = np.ones((size, size), dtype=np.uint8)
        solid_mask[window_mask] = 0
        solid_mask[subject_mask] = 1

    return SegmentationResult(
        subject_mask=subject_mask,
        solid_mask=solid_mask,
        window_mask=window_mask,
        canvas_rgb=canvas_rgb,
        used_ai=used_ai,
        method=method,
    )
