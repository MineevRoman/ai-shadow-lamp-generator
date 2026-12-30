"""Validated configuration models and hardware preset loading."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
LED_PRESETS_PATH = PROJECT_ROOT / "source" / "presets" / "led_presets.yaml"
MODELS_CACHE_DIR = PROJECT_ROOT / "models" / "cache"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
PRODUCTION_DIR = PROJECT_ROOT / "production"


class LedPreset(BaseModel):
    """Physical dimensions of a supported LED emitter module (in millimeters)."""

    label: str
    pocket_diameter_mm: float = Field(gt=0.0)
    pocket_depth_mm: float = Field(gt=0.0)
    emitter_diameter_mm: float = Field(gt=0.0)
    emitter_offset_from_bottom_mm: float = Field(gt=0.0)
    default_led_z_mm: float = Field(gt=0.0)
    notes: str = ""


def load_led_presets(path: Path = LED_PRESETS_PATH) -> dict[str, LedPreset]:
    """Load LED presets from YAML registry."""
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    presets_raw = raw.get("presets", {})
    return {name: LedPreset.model_validate(data) for name, data in presets_raw.items()}


def get_led_preset(name: str, path: Path = LED_PRESETS_PATH) -> LedPreset:
    """Fetch a single LED preset by name or raise a descriptive ValueError."""
    presets = load_led_presets(path)
    if name not in presets:
        available = ", ".join(sorted(presets))
        raise ValueError(f"Unknown LED preset '{name}'. Available presets: {available}")
    return presets[name]


class SilhouetteConfig(BaseModel):
    """Parameters governing image segmentation, polarity, and 2D topology repair."""

    ai_mode: Literal["auto", "always", "never"] = "auto"
    ai_model: Literal["isnet-general-use", "u2net", "silueta"] = "isnet-general-use"
    canvas_resolution: int = Field(default=512, ge=128, le=2048)
    threshold: int = Field(default=128, ge=1, le=254)
    invert: bool = False
    polarity: Literal["light_silhouette", "dark_shadow"] = "light_silhouette"
    window_margin_ratio: float = Field(default=0.08, ge=0.03, le=0.25)
    min_bridge_width_mm: float = Field(default=1.4, ge=1.2, le=5.0)
    min_feature_area_mm2: float = Field(default=1.2, ge=0.4, le=25.0)
    simplify_tolerance_mm: float = Field(default=0.12, ge=0.02, le=1.0)
    lamp_center_x: float = Field(default=0.5, ge=0.05, le=0.95)
    lamp_center_y: float = Field(default=0.5, ge=0.05, le=0.95)
    subject_scale: float = Field(default=1.0, ge=0.35, le=2.0)
    no_bridges: bool = False
    seam_stitch_px: int = Field(default=0, ge=0, le=24)
    radial_thicken_mm: float = Field(default=0.0, ge=0.0, le=3.0)


class LampGeometryConfig(BaseModel):
    """Physical and optical parameters for lamp shade and LED base generation."""

    lamp_type: Literal["cylinder", "box", "wall_mount", "wall_box", "wall_round", "wall_hex"] = (
        "cylinder"
    )
    assembly_mode: Literal["split-parts", "single-body"] = "split-parts"
    power_mode: Literal["wired", "battery_3aaa"] = "wired"
    led_preset: str = "led_tealight_38mm"
    inner_radius_mm: float = Field(default=36.0, ge=22.0, le=120.0)
    wall_thickness_mm: float = Field(default=1.6, ge=1.2, le=5.0)
    total_height_mm: float = Field(default=96.0, ge=28.0, le=250.0)
    base_plate_height_mm: float = Field(default=4.0, ge=2.4, le=15.0)
    bottom_collar_height_mm: float = Field(default=14.0, ge=5.0, le=40.0)
    top_rim_height_mm: float = Field(default=8.0, ge=4.0, le=30.0)
    led_z_mm: float = Field(default=52.0, ge=15.0, le=220.0)
    wall_distance_mm: float = Field(default=250.0, ge=80.0, le=1500.0)
    projection_width_mm: float = Field(default=220.0, ge=40.0, le=1200.0)
    wall_sector_angle_deg: float = Field(default=360.0, ge=20.0, le=360.0)
    wall_sector_center_deg: float = Field(default=90.0, ge=0.0, lt=360.0)
    wall_sector_mapping: Literal["auto", "planar", "arc", "canvas"] = "auto"
    repeat_count: int = Field(default=1, ge=1, le=4)
    include_cap: bool = True
    clearance_mm: float = Field(default=0.25, ge=0.10, le=0.60)
    cylinder_sections: int = Field(default=128, ge=64, le=360)

    @property
    def outer_radius_mm(self) -> float:
        return self.inner_radius_mm + self.wall_thickness_mm

    @property
    def angular_span_deg(self) -> float:
        return 2.0 * math.degrees(
            math.atan((self.projection_width_mm / 2.0) / self.wall_distance_mm)
        )

    @property
    def effective_projection_height_mm(self) -> float:
        return self.projection_width_mm

    @property
    def max_wall_radius_mm(self) -> float:
        if self.lamp_type == "box":
            return self.outer_radius_mm * math.sqrt(2.0)
        return self.outer_radius_mm

    @property
    def front_cap_thickness_mm(self) -> float:
        if self.lamp_type == "wall_hex":
            return 3.5
        return 2.4 if self.lamp_type in ("wall_mount", "wall_box", "wall_round") else 0.0

    @property
    def wall_hex_battery_box_height_mm(self) -> float:
        """Height of the optional rear 3xAAA battery compartment under wall_hex base."""
        if self.lamp_type == "wall_hex" and self.power_mode == "battery_3aaa":
            return 16.5
        return 0.0

    @property
    def wall_hex_outer_circumradius_mm(self) -> float:
        """Outer corner circumradius of the regular flat-top hexagon."""
        return self.outer_radius_mm / math.cos(math.radians(30.0))

    @property
    def wall_hex_base_outer_apothem_mm(self) -> float:
        """Outer apothem of the hexagonal base and decorative cap (slim seating groove lip)."""
        return self.outer_radius_mm + self.clearance_mm + 1.65

    @property
    def wall_hex_cap_inner_z_mm(self) -> float:
        """World Z of the flat inner ceiling of the front decorative cap."""
        return self.total_height_mm - self.front_cap_thickness_mm

    @property
    def wall_hex_cap_lip_z_mm(self) -> float:
        """World Z of the back edge of the cap's hexagonal panel-locking lip."""
        return max(self.led_z_mm + 1.5, self.wall_hex_cap_inner_z_mm - 4.0)

    @property
    def wall_hex_inner_shadow_apothem_mm(self) -> float:
        """Innermost illuminated apothem on wall Z=0 clearing the bottom rail."""
        denom = max(1.0, self.led_z_mm - (self.bottom_collar_height_mm + 0.5))
        return self.outer_radius_mm * self.led_z_mm / denom

    @property
    def wall_hex_inner_shadow_circumradius_mm(self) -> float:
        """Circumradius of the inner shadow hexagon projected on wall Z=0."""
        return self.wall_hex_inner_shadow_apothem_mm / math.cos(math.radians(30.0))

    @property
    def wall_box_inner_half_x_mm(self) -> float:
        return self.inner_radius_mm

    @property
    def wall_box_inner_half_y_mm(self) -> float:
        return self.inner_radius_mm * 1.25

    @property
    def wall_box_outer_half_x_mm(self) -> float:
        return self.wall_box_inner_half_x_mm + self.wall_thickness_mm

    @property
    def wall_box_outer_half_y_mm(self) -> float:
        return self.wall_box_inner_half_y_mm + self.wall_thickness_mm

    @property
    def wall_box_inner_shadow_half_x_mm(self) -> float:
        denom = max(1.0, self.led_z_mm - (self.bottom_collar_height_mm + 1.0))
        return self.wall_box_outer_half_x_mm * self.led_z_mm / denom

    @property
    def wall_box_inner_shadow_half_y_mm(self) -> float:
        denom = max(1.0, self.led_z_mm - (self.bottom_collar_height_mm + 1.0))
        return self.wall_box_outer_half_y_mm * self.led_z_mm / denom

    @property
    def wall_mount_plate_height_mm(self) -> float:
        return max(5.0, self.base_plate_height_mm)

    @property
    def wall_mount_inner_halo_radius_mm(self) -> float:
        """Minimum illuminated radius on wall Z=0 clearing the bottom bayonet collar."""
        denom = max(1.0, self.led_z_mm - (self.bottom_collar_height_mm + 1.5))
        return self.outer_radius_mm * self.led_z_mm / denom

    @property
    def wall_mount_safe_inner_radius_mm(self) -> float:
        """Safe inner radius on wall Z=0 clearing both bayonet collar and mounting flange."""
        r_collar = self.wall_mount_inner_halo_radius_mm
        flange_r = self.outer_radius_mm + 16.0
        denom = max(1.0, self.led_z_mm - self.wall_mount_plate_height_mm)
        r_flange = flange_r * self.led_z_mm / denom
        return max(r_collar, r_flange) + 2.0

    @property
    def resolved_wall_sector_mapping(self) -> Literal["planar", "arc", "canvas"]:
        """Resolve 'auto' wall sector mapping based on angular span."""
        if self.wall_sector_mapping != "auto":
            return self.wall_sector_mapping
        if self.wall_sector_angle_deg >= 359.5:
            return "canvas"
        if self.wall_sector_angle_deg <= 135.0:
            return "planar"
        return "arc"

    @property
    def wall_window_scale(self) -> float:
        """Ratio mapping projection-wall millimeters to lamp-outer-wall millimeters."""
        if self.lamp_type == "wall_hex":
            r_in = self.wall_hex_inner_shadow_circumradius_mm
            r_out = max(r_in + 10.0, (self.projection_width_mm / 2.0) * 0.90)
            r_mid = 0.5 * (r_in + r_out)
            return self.outer_radius_mm / r_mid
        if self.lamp_type in ("wall_mount", "wall_round"):
            r_in = self.wall_mount_inner_halo_radius_mm
            r_out = max(r_in + 10.0, (self.projection_width_mm / 2.0) * 0.88)
            r_mid = 0.5 * (r_in + r_out)
            return self.outer_radius_mm / r_mid
        if self.lamp_type == "wall_box":
            r_in = max(
                self.wall_box_inner_shadow_half_x_mm, self.wall_box_inner_shadow_half_y_mm
            )
            r_out = max(r_in + 10.0, (self.projection_width_mm / 2.0) * 0.90)
            r_mid = 0.5 * (r_in + r_out)
            return self.outer_radius_mm / r_mid
        return self.outer_radius_mm / self.wall_distance_mm

    @property
    def shade_groove_depth_mm(self) -> float:
        return min(2.5, self.base_plate_height_mm - 1.2)

    @property
    def shade_world_z_bottom_mm(self) -> float:
        """Z coordinate of shade bottom in assembled world pose."""
        if self.assembly_mode == "single-body":
            return self.base_plate_height_mm - self.shade_groove_depth_mm
        return self.base_plate_height_mm - self.shade_groove_depth_mm + 0.3

    @model_validator(mode="after")
    def validate_geometry_and_optics(self) -> LampGeometryConfig:
        if self.led_z_mm < self.bottom_collar_height_mm:
            raise ValueError(
                f"led_z_mm ({self.led_z_mm}) must be >= bottom_collar_height_mm "
                f"({self.bottom_collar_height_mm})"
            )
        if self.led_z_mm > self.total_height_mm - self.top_rim_height_mm:
            raise ValueError(
                f"led_z_mm ({self.led_z_mm}) must be <= total_height_mm - top_rim_height_mm "
                f"({self.total_height_mm - self.top_rim_height_mm})"
            )
        if self.bottom_collar_height_mm + self.top_rim_height_mm + 16.0 > self.total_height_mm:
            raise ValueError(
                "total_height_mm is too small for bottom_collar_height_mm + top_rim_height_mm"
            )

        if self.lamp_type == "wall_hex":
            if self.led_z_mm < self.bottom_collar_height_mm + 16.0:
                raise ValueError(
                    f"wall_hex requires led_z_mm ({self.led_z_mm}) >= "
                    f"bottom_collar_height_mm + 16.0 ({self.bottom_collar_height_mm + 16.0})"
                )
            if self.include_cap:
                cap_clearance = self.wall_hex_cap_inner_z_mm - self.led_z_mm
                if cap_clearance < 3.0:
                    raise ValueError(
                        "wall_hex requires total_height_mm - front_cap_thickness_mm - led_z_mm "
                        f">= 3.0 mm for LED clearance & cap groove (got {cap_clearance:.1f} mm)"
                    )
            r_inner_hex = self.wall_hex_inner_shadow_circumradius_mm
            r_outer_hex = (self.projection_width_mm / 2.0) * 0.90
            if r_outer_hex < r_inner_hex + 30.0:
                min_proj_w = ((r_inner_hex + 30.0) / 0.90) * 2.0
                raise ValueError(
                    f"projection_width_mm ({self.projection_width_mm:.1f} mm) is too small for "
                    f"wall_hex projection (requires >= {min_proj_w:.1f} mm)"
                )
        elif self.lamp_type in ("wall_box", "wall_round"):
            if self.led_z_mm < self.bottom_collar_height_mm + 12.0:
                raise ValueError(
                    f"{self.lamp_type} requires led_z_mm ({self.led_z_mm}) >= "
                    f"bottom_collar_height_mm + 12.0 ({self.bottom_collar_height_mm + 12.0})"
                )
            front_clearance = (self.total_height_mm - self.front_cap_thickness_mm) - self.led_z_mm
            if front_clearance < 10.0:
                raise ValueError(
                    f"Thermal clearance to front glare-shield cap ({front_clearance:.1f} mm) "
                    "must be >= 10.0 mm"
                )
            r_inner_box = (
                self.wall_mount_inner_halo_radius_mm
                if self.lamp_type == "wall_round"
                else max(
                    self.wall_box_inner_shadow_half_x_mm, self.wall_box_inner_shadow_half_y_mm
                )
            )
            r_outer_box = (self.projection_width_mm / 2.0) * 0.90
            if r_outer_box < r_inner_box + 20.0:
                min_proj_w = ((r_inner_box + 20.0) / 0.90) * 2.0
                raise ValueError(
                    f"projection_width_mm ({self.projection_width_mm:.1f} mm) is too small for "
                    f"{self.lamp_type} projection (requires >= {min_proj_w:.1f} mm)"
                )
        elif self.lamp_type == "wall_mount":
            if self.led_z_mm < self.bottom_collar_height_mm + 16.0:
                raise ValueError(
                    f"wall_mount requires led_z_mm ({self.led_z_mm}) >= "
                    f"bottom_collar_height_mm + 16.0 ({self.bottom_collar_height_mm + 16.0})"
                )
            front_clearance = (self.total_height_mm - self.front_cap_thickness_mm) - self.led_z_mm
            if front_clearance < 10.0:
                raise ValueError(
                    f"Thermal clearance to front glare-shield cap ({front_clearance:.1f} mm) "
                    "must be >= 10.0 mm"
                )
            r_inner_halo = (
                self.wall_mount_inner_halo_radius_mm
                if self.resolved_wall_sector_mapping == "canvas"
                else self.wall_mount_safe_inner_radius_mm
            )
            if self.wall_sector_mapping == "planar" and self.wall_sector_angle_deg > 160.0:
                raise ValueError(
                    "wall_sector_mapping='planar' requires wall_sector_angle_deg <= 160 deg; "
                    "use 'arc' or 'auto' for wider sectors"
                )
            if self.repeat_count > 1 and self.repeat_count * self.wall_sector_angle_deg > 345.0:
                raise ValueError(
                    f"repeat_count={self.repeat_count} overlaps wall_mount angular sectors "
                    f"({self.repeat_count * self.wall_sector_angle_deg:.1f} deg > 345 deg)"
                )
            r_outer_halo = (self.projection_width_mm / 2.0) * 0.84
            if r_outer_halo < r_inner_halo + 20.0:
                min_proj_w = ((r_inner_halo + 20.0) / 0.84) * 2.0
                raise ValueError(
                    f"projection_width_mm ({self.projection_width_mm:.1f} mm) is too small for "
                    f"wall_mount halo outside backplate shadow (requires >= {min_proj_w:.1f} mm)"
                )
        else:
            span_deg = self.angular_span_deg
            if span_deg >= 110.0:
                raise ValueError(
                    f"Horizontal angular span ({span_deg:.1f} deg) must be < 110 deg "
                    "so rays remain cleanly on the front hemisphere"
                )
            if self.repeat_count > 1 and self.repeat_count * span_deg > 345.0:
                raise ValueError(
                    f"repeat_count={self.repeat_count} overlaps angular sectors "
                    f"({self.repeat_count * span_deg:.1f} deg > 345 deg)"
                )

            # Verify vertical rays clear solid collar and top rim with >= 1.5 mm margin
            z_delta = (self.max_wall_radius_mm / self.wall_distance_mm) * (
                self.effective_projection_height_mm / 2.0
            )
            z_low = self.led_z_mm - z_delta
            z_high = self.led_z_mm + z_delta
            min_allowed_z = self.bottom_collar_height_mm + 1.5
            max_allowed_z = self.total_height_mm - self.top_rim_height_mm - 1.5
            if z_low < min_allowed_z or z_high > max_allowed_z:
                raise ValueError(
                    f"Projected vertical window on lamp wall [{z_low:.1f}, {z_high:.1f}] mm "
                    f"must fit inside [{min_allowed_z:.1f}, {max_allowed_z:.1f}] mm "
                    "(adjust projection_width_mm, wall_distance_mm, led_z_mm, or total_height_mm)"
                )

        preset = get_led_preset(self.led_preset)
        max_pocket_radius = self.inner_radius_mm - self.clearance_mm - 1.5
        if preset.pocket_diameter_mm / 2.0 + 2.0 > max_pocket_radius:
            min_inner = preset.pocket_diameter_mm / 2.0 + 3.5 + self.clearance_mm
            raise ValueError(
                f"LED preset '{self.led_preset}' (pocket {preset.pocket_diameter_mm} mm) "
                f"requires inner_radius_mm >= {min_inner:.1f} mm "
                f"(got {self.inner_radius_mm:.1f} mm)"
            )

        thermal_gap = self.inner_radius_mm - preset.emitter_diameter_mm / 2.0
        if thermal_gap < 10.0:
            raise ValueError(
                f"Thermal gap from LED emitter to wall ({thermal_gap:.1f} mm) must be >= 10.0 mm"
            )
        return self


class PipelineConfig(BaseModel):
    """Top-level configuration uniting silhouette, geometry, and optical gating."""

    silhouette: SilhouetteConfig = Field(default_factory=SilhouetteConfig)
    geometry: LampGeometryConfig = Field(default_factory=LampGeometryConfig)
    min_stencil_iou: float = Field(default=0.92, ge=0.5, le=1.0)
