"""Scientific frame preparation shared by interactive scenes and future recording.

World coordinates are always ML/AP/DV micrometres. Image rows run dorsal to
ventral and columns run left to right. No GPU or native library is imported.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .data import PreparedData

FEATURES = ("rms_lf", "rms_ap", "spike_amplitude")
LABELS = {"rms_lf": "LF RMS", "rms_ap": "AP RMS", "spike_amplitude": "Spike amplitude"}
UNITS = {"rms_lf": "dB rel. V", "rms_ap": "dB rel. V", "spike_amplitude": "V"}


@dataclass(frozen=True)
class DemoState:
    mode: str = "features"
    feature: str = "rms_lf"
    ap_um: float = -1200.0
    point_size_px: float = 2.0
    brain_opacity: float = 0.08
    plane_opacity: float = 0.65
    fade_width_um: float = 150.0
    orbit_degrees: float = 0.0
    playing: bool = False
    orbit_speed_deg_s: float = 12.0
    feature_hold_s: float = 3.0
    sweep_speed_um_s: float = 400.0
    camera_eye: tuple[float, float, float] = (2.6, 2.2, 2.8)
    camera_up: tuple[float, float, float] = (0.0, 0.0, 1.0)

    def __post_init__(self):
        eye, up = np.asarray(self.camera_eye), np.asarray(self.camera_up)
        if (
            eye.shape != (3,)
            or up.shape != (3,)
            or not np.isfinite(eye).all()
            or not np.isfinite(up).all()
            or np.linalg.norm(eye) == 0
            or np.linalg.norm(up) == 0
            or np.linalg.norm(np.cross(eye, up))
            <= 1e-8 * np.linalg.norm(eye) * np.linalg.norm(up)
        ):
            raise ValueError(
                "camera eye/up must be finite nonzero triples and nonparallel"
            )
        object.__setattr__(self, "camera_eye", tuple(float(v) for v in eye))
        object.__setattr__(self, "camera_up", tuple(float(v) for v in up))
        if self.mode not in ("features", "sweep") or self.feature not in FEATURES:
            raise ValueError("unknown demo mode or feature")
        if self.mode == "sweep" and self.feature != "rms_lf":
            raise ValueError("the sweep demo uses rms_lf only")
        for name in (
            "ap_um",
            "point_size_px",
            "brain_opacity",
            "plane_opacity",
            "fade_width_um",
            "orbit_degrees",
            "orbit_speed_deg_s",
            "feature_hold_s",
            "sweep_speed_um_s",
        ):
            if not np.isfinite(getattr(self, name)):
                raise ValueError(f"{name} must be finite")
        if (
            self.point_size_px <= 0
            or self.fade_width_um <= 0
            or self.feature_hold_s <= 0
        ):
            raise ValueError("point size, fade width and feature hold must be positive")
        if not 0 <= self.brain_opacity <= 1 or not 0 <= self.plane_opacity <= 1:
            raise ValueError("opacity must be between zero and one")
        if self.sweep_speed_um_s < 0:
            raise ValueError("sweep speed must be nonnegative")


@dataclass(frozen=True)
class FrameData:
    channel_colors: np.ndarray
    slice_rgba: np.ndarray
    plane_corners_um: np.ndarray
    ap_um: float
    feature: str
    label: str
    unit: str
    color_range: tuple[float, float]


def scalar_rgba(values, palette, color_range) -> np.ndarray:
    """Match the website's interpolated 256-entry LUT, including rounding."""
    # JavaScript promotes float32 artifacts to Number before normalization.
    values = np.asarray(values, dtype=np.float64)
    palette = np.asarray(palette)
    low, high = color_range
    if palette.shape != (256, 3) or not np.isfinite([low, high]).all() or high <= low:
        raise ValueError(
            "a 256 RGB palette and an increasing finite range are required"
        )
    finite = np.isfinite(values)
    scaled = np.clip((np.where(finite, values, low) - low) / (high - low), 0, 1) * 255
    lower = np.floor(scaled).astype(np.intp)
    upper = np.minimum(lower + 1, 255)
    local = scaled - lower
    rgb = np.floor(
        palette[lower].astype(float)
        + (palette[upper].astype(float) - palette[lower]) * local[..., None]
        + 0.5
    )
    rgba = np.empty(values.shape + (4,), dtype=np.uint8)
    rgba[..., :3] = rgb
    rgba[..., 3] = np.where(finite, 255, 0)
    return np.ascontiguousarray(rgba)


class DemoController:
    """Own one AP position and keep both panels on the same voxel center."""

    def __init__(
        self,
        data: PreparedData,
        state: DemoState | None = None,
        *,
        palette_mode="shared",
        channel_selection="all",
    ):
        if palette_mode not in ("shared", "feature"):
            raise ValueError("unknown palette mode")
        self.palette_mode = palette_mode
        self._palettes = {}
        self.data = data
        from .selection import outer_shell_mask

        if channel_selection not in ("all", "inside-shell"):
            raise ValueError("unknown channel selection")
        self.channel_selection = channel_selection
        if channel_selection == "inside-shell":
            if getattr(data, "brain_positions_um", None) is None:
                raise ValueError(
                    "inside-shell selection requires a prepared outer shell"
                )
            self.channel_mask = outer_shell_mask(
                data.positions_um, data.brain_positions_um, data.brain_indices
            )
        else:
            self.channel_mask = np.ones(len(data.positions_um), dtype=bool)
        if not self.channel_mask.any():
            raise ValueError("channel display selection is empty")
        self.display_positions_um = np.ascontiguousarray(
            data.positions_um[self.channel_mask]
        )
        self.state = state or DemoState()
        self._elapsed = 0.0
        self._anchor = self.state
        self._channel_cache = {}
        self._frame_key = None
        self._frame = None
        self.set_state(ap_um=self.state.ap_um)

    def selection_receipt(self):
        from .selection import selection_receipt

        return selection_receipt(self.data, self.channel_mask, self.channel_selection)

    def palette_for_feature(self, feature):
        """Resolve one immutable LUT for points, plane and native legend together."""
        if feature not in FEATURES:
            raise ValueError("unknown feature")
        if self.palette_mode == "shared" or feature == "rms_lf":
            return self.data.palette
        if feature not in self._palettes:
            import json
            from .presentation import ASSET_ROOT

            name = {"rms_ap": "plasma", "spike_amplitude": "inferno"}[feature]
            payload = json.loads(
                (ASSET_ROOT / "colormaps" / f"{name}.json").read_text()
            )
            palette = np.array(payload["rgb"], dtype=np.uint8)
            if palette.shape != (256, 3):
                raise ValueError("feature LUT must be 256x3")
            palette.setflags(write=False)
            self._palettes[feature] = palette
        return self._palettes[feature]

    @property
    def _grid(self):
        if self.state.mode == "features":
            return self.data.annotation.shape, self.data.anatomy_affine, 0
        return self.data.prediction.shape, self.data.prediction_affine, 1

    @property
    def ap_bounds_um(self) -> tuple[float, float]:
        shape, affine, axis = self._grid
        a = float(affine[1, 3])
        b = float(a + affine[1, axis] * (shape[axis] - 1))
        return min(a, b), max(a, b)

    def _snap(self, ap_um):
        shape, affine, axis = self._grid
        index = int(
            np.clip(
                np.floor((ap_um - affine[1, 3]) / affine[1, axis] + 0.5),
                0,
                shape[axis] - 1,
            )
        )
        return index, float(affine[1, 3] + index * affine[1, axis])

    def set_state(self, **changes):
        state = replace(self.state, **changes)
        self.state = state
        _, ap_um = self._snap(state.ap_um)
        self.state = replace(state, ap_um=ap_um)
        self._anchor = self.state
        self._elapsed = 0.0

    def advance(self, elapsed_s: float):
        """Advance by a time delta; use accumulated unsnapped time for motion."""
        if not np.isfinite(elapsed_s) or elapsed_s < 0:
            raise ValueError("elapsed time must be finite and nonnegative")
        if not self.state.playing:
            return
        self._elapsed += elapsed_s
        anchor = self._anchor
        orbit = (anchor.orbit_degrees + self._elapsed * anchor.orbit_speed_deg_s) % 360
        if anchor.mode == "features":
            feature_index = (
                FEATURES.index(anchor.feature)
                + int(self._elapsed / anchor.feature_hold_s)
            ) % len(FEATURES)
            self.state = replace(
                self.state, feature=FEATURES[feature_index], orbit_degrees=orbit
            )
        else:
            low, high = self.ap_bounds_um
            span = high - low
            # Start at the current AP, head posterior, then reverse at each boundary.
            phase = (high - anchor.ap_um + self._elapsed * anchor.sweep_speed_um_s) % (
                2 * span
            )
            ap_um = high - phase if phase <= span else low + phase - span
            _, ap_um = self._snap(ap_um)
            self.state = replace(self.state, ap_um=ap_um, orbit_degrees=orbit)

    def _regional_slice(self, index, feature):
        indices = self.data.annotation[index, :, :].T
        ids = self.data.annotation_ids[indices]
        regional_ids = np.abs(self.data.regional_ids)
        order = np.argsort(regional_ids)
        sorted_ids = regional_ids[order]
        locations = np.searchsorted(sorted_ids, np.abs(ids))
        safe = np.minimum(locations, len(sorted_ids) - 1)
        matched = (
            (locations < len(sorted_ids))
            & (sorted_ids[safe] == np.abs(ids))
            & (ids != 0)
        )
        values = np.full(ids.shape, np.nan, dtype=np.float32)
        values[matched] = self.data.regional_values[feature][order[safe[matched]]]
        return scalar_rgba(
            values, self.palette_for_feature(feature), self.data.ranges[feature]
        )

    def _corners(self, index):
        shape, affine, axis = self._grid
        ml_axis, dv_axis = (1, 2) if axis == 0 else (0, 2)
        coordinates = np.zeros((4, 3), dtype=float)
        coordinates[:, axis] = index
        coordinates[:, ml_axis] = [
            -0.5,
            -0.5,
            shape[ml_axis] - 0.5,
            shape[ml_axis] - 0.5,
        ]
        coordinates[:, dv_axis] = [
            -0.5,
            shape[dv_axis] - 0.5,
            -0.5,
            shape[dv_axis] - 0.5,
        ]
        return np.ascontiguousarray(
            coordinates @ affine[:3, :3].T + affine[:3, 3], dtype=np.float32
        )

    def frame(self) -> FrameData:
        state = self.state
        index, ap_um = self._snap(state.ap_um)
        key = (state.mode, state.feature, index, state.fade_width_um)
        if key == self._frame_key:
            return self._frame
        feature = state.feature
        if feature not in self._channel_cache:
            self._channel_cache[feature] = scalar_rgba(
                self.data.values[feature][self.channel_mask],
                self.palette_for_feature(feature),
                self.data.ranges[feature],
            )
        colors = self._channel_cache[feature]
        if state.mode == "features":
            pixels = self._regional_slice(index, feature)
        else:
            colors = colors.copy()
            distance = (self.display_positions_um[:, 1] - ap_um) / state.fade_width_um
            colors[:, 3] = np.floor(colors[:, 3] * np.exp(-0.5 * distance**2) + 0.5)
            values = self.data.prediction[:, index, :].T
            # W39 zero is the declared outside sentinel, not a measurement.
            pixels = scalar_rgba(
                np.where(values == 0, np.nan, values),
                self.palette_for_feature(feature),
                self.data.ranges[feature],
            )
        self._frame = FrameData(
            colors,
            pixels,
            self._corners(index),
            ap_um,
            feature,
            LABELS[feature],
            UNITS[feature],
            self.data.ranges[feature],
        )
        self._frame_key = key
        return self._frame
