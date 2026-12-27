"""Deterministic generator for reference silhouettes and synthetic photo fixtures."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from pipeline.config import PROJECT_ROOT

EXAMPLES_DIR = PROJECT_ROOT / "source" / "examples"


def generate_asymmetric_cat(path: Path, size: int = 512) -> Path:
    """Create an asymmetric sitting cat silhouette with bright eye cutouts.

    In light_silhouette mode the cat becomes an open cutout and the two bright
    eyes become floating solid islands that exercise automatic bridging.
    Horizontal asymmetry (seated body on left, sweeping curved tail on right,
    left ear taller) catches any accidental mirror-flip in projection math.
    """
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)

    # Seated body shifted slightly left
    draw.ellipse((110, 225, 290, 445), fill=0)
    # Flat seated base & front paw pointing right
    draw.rounded_rectangle((115, 395, 315, 448), radius=24, fill=0)

    # Sweeping curved tail rising sharply on the right side
    tail_points = [
        (260, 420),
        (335, 415),
        (395, 365),
        (435, 275),
        (445, 195),
        (418, 160),
        (382, 175),
        (388, 220),
        (368, 295),
        (320, 355),
        (255, 370),
    ]
    draw.polygon(tail_points, fill=0)
    draw.ellipse((380, 152, 442, 208), fill=0)

    # Head above the left body
    draw.ellipse((125, 118, 275, 265), fill=0)
    # Left ear (taller, sharp) and right ear (slightly shorter)
    draw.polygon([(130, 165), (140, 56), (195, 132)], fill=0)
    draw.polygon([(205, 134), (252, 82), (268, 170)], fill=0)

    # Two bright white circular eyes (radius 18 px -> area > min_feature_area_mm2)
    draw.ellipse((152, 168, 188, 204), fill=255)
    draw.ellipse((212, 168, 248, 204), fill=255)

    img.save(path)
    return path


def generate_concentric_rings(path: Path, size: int = 512) -> Path:
    """Create bold concentric rings requiring chained multi-level auto-bridges."""
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    c = size // 2

    # Outer dark ring, white gap, middle dark ring, white gap, inner solid disk
    draw.ellipse((c - 205, c - 205, c + 205, c + 205), fill=0)
    draw.ellipse((c - 155, c - 155, c + 155, c + 155), fill=255)
    draw.ellipse((c - 115, c - 115, c + 115, c + 115), fill=0)
    draw.ellipse((c - 70, c - 70, c + 70, c + 70), fill=255)
    draw.ellipse((c - 38, c - 38, c + 38, c + 38), fill=0)

    img.save(path)
    return path


def generate_synthetic_photo(path: Path, size: int = 512) -> Path:
    """Create a non-binary RGB image (gradient background + dark bird-like subject)."""
    y = np.linspace(0.0, 1.0, size, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, size, dtype=np.float32)[None, :]
    r = np.clip(185 + 55 * x - 30 * y, 0, 255)
    g = np.clip(195 + 30 * (1.0 - x) + 25 * y, 0, 255)
    b = np.broadcast_to(np.clip(225 - 60 * y, 0, 255), (size, size))
    rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)

    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Asymmetric crescent moon & spire on smooth gradient background
    draw.ellipse((110, 95, 370, 355), fill=(24, 30, 42))
    draw.ellipse((185, 110, 415, 325), fill=(195, 200, 215))
    draw.polygon([(260, 240), (315, 395), (220, 410)], fill=(28, 34, 48))
    draw.ellipse((135, 340, 355, 430), fill=(26, 32, 46))

    img.save(path)
    return path


def generate_circular_mandala(path: Path, size: int = 1024) -> Path:
    """Create a 12-fold symmetric 360-degree circular mandala stencil for wall-mount lamps.

    Uses black (#000000) cutouts on a white (#FFFFFF) solid frame with:
      - Clear white central hub (r < 0.36 * R_out -> clears mounting backplate shadow)
      - 3 concentric rings of 12 petals/diamonds separated by continuous radial & ring ribs
      - Zero floating islands so 3D printing requires no bridges or supports
    """
    img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(img)
    cx = cy = (size - 1) / 2.0
    r_max = size * 0.42  # matches 84% central window (outer diameter ~860 px)

    n_sectors = 12
    step = 2.0 * math.pi / n_sectors

    def _pt(radius: float, angle: float) -> tuple[float, float]:
        return (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    # Ring 1 (inner): 12 rounded teardrop/petal cutouts (r in [0.36, 0.52] * r_max)
    for k in range(n_sectors):
        a = k * step
        poly = [
            _pt(0.36 * r_max, a),
            _pt(0.41 * r_max, a - 0.14),
            _pt(0.49 * r_max, a - 0.16),
            _pt(0.54 * r_max, a),
            _pt(0.49 * r_max, a + 0.16),
            _pt(0.41 * r_max, a + 0.14),
        ]
        draw.polygon(poly, fill=0)

    # Ring 2 (middle, staggered +15 deg): 12 bold diamond cutouts (r in [0.58, 0.77] * r_max)
    for k in range(n_sectors):
        a = (k + 0.5) * step
        poly = [
            _pt(0.57 * r_max, a),
            _pt(0.67 * r_max, a - 0.18),
            _pt(0.77 * r_max, a),
            _pt(0.67 * r_max, a + 0.18),
        ]
        draw.polygon(poly, fill=0)

    # Ring 3 (outer): 12 sunburst fan arches (r in [0.80, 0.99] * r_max)
    for k in range(n_sectors):
        a = k * step
        poly = [
            _pt(0.80 * r_max, a - 0.13),
            _pt(0.92 * r_max, a - 0.19),
            _pt(0.99 * r_max, a - 0.11),
            _pt(1.00 * r_max, a),
            _pt(0.99 * r_max, a + 0.11),
            _pt(0.92 * r_max, a + 0.19),
            _pt(0.80 * r_max, a + 0.13),
        ]
        draw.polygon(poly, fill=0)

    img.save(path)
    return path


def generate_all_examples(out_dir: Path = EXAMPLES_DIR) -> dict[str, Path]:
    """Generate all deterministic example fixture images."""
    out_dir.mkdir(parents=True, exist_ok=True)
    return {
        "asymmetric_cat": generate_asymmetric_cat(out_dir / "asymmetric_cat.png"),
        "concentric_rings": generate_concentric_rings(out_dir / "concentric_rings.png"),
        "synthetic_photo": generate_synthetic_photo(out_dir / "synthetic_photo.png"),
        "circular_mandala": generate_circular_mandala(out_dir / "circular_mandala.png"),
    }


if __name__ == "__main__":
    paths = generate_all_examples()
    for name, file_path in paths.items():
        print(f"Generated {name}: {file_path}")
