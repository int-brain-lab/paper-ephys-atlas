"""Integer-frame production timelines, independent of native rendering and clocks."""

from dataclasses import dataclass, replace
from numbers import Integral

import numpy as np

from .controller import FEATURES, DemoState


@dataclass(frozen=True)
class VideoTimeline:
    """Deterministic configurable shots with direct, out-of-order frame access.

    Encoded timestamps are index/FPS. The sweep includes both volume endpoints;
    the orbit omits a duplicate closing pose. Feature holds use integer frames.
    """

    initial: DemoState
    ap_bounds_um: tuple[float, float]
    fps: int = 30
    frame_count: int = 540

    def __post_init__(self):
        for name in ("fps", "frame_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        bounds = np.asarray(self.ap_bounds_um, dtype=float)
        if (
            bounds.shape != (2,)
            or not np.isfinite(bounds).all()
            or bounds[0] >= bounds[1]
        ):
            raise ValueError("AP bounds must be a finite increasing pair")
        object.__setattr__(self, "ap_bounds_um", tuple(float(v) for v in bounds))
        if self.initial.mode == "features" and self.frame_count % len(FEATURES):
            raise ValueError("feature timeline needs equal integer-frame holds")
        if self.initial.mode == "sweep" and self.frame_count < 2:
            raise ValueError("sweep timeline needs at least two frames")

    @property
    def duration_s(self):
        return self.frame_count / self.fps

    def state_at_frame(self, index: int) -> DemoState:
        """Return an absolute camera and requested AP; the controller snaps AP."""
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise ValueError("frame index must be an integer")
        if not 0 <= index < self.frame_count:
            raise ValueError("frame index outside timeline")
        state = self.initial
        angle = state.orbit_degrees
        if state.mode == "features":
            angle += 360 * index / self.frame_count
            hold = self.frame_count // len(FEATURES)
            feature = FEATURES[
                (FEATURES.index(state.feature) + index // hold) % len(FEATURES)
            ]
            ap_um = state.ap_um
        else:
            feature = "rms_lf"
            low, high = self.ap_bounds_um
            ap_um = high - (high - low) * index / (self.frame_count - 1)
        radians = np.deg2rad(angle)
        rotation = np.array(
            [
                [np.cos(radians), -np.sin(radians), 0],
                [np.sin(radians), np.cos(radians), 0],
                [0, 0, 1],
            ]
        )
        return replace(
            state,
            feature=feature,
            ap_um=ap_um,
            camera_eye=tuple(rotation @ state.camera_eye),
            camera_up=tuple(rotation @ state.camera_up),
            orbit_degrees=0,
            orbit_speed_deg_s=0,
            playing=False,
        )

    def acceptance_indices(self):
        """Include endpoints, feature transitions and representative camera angles."""
        indices = {0, self.frame_count - 1}
        indices.update(round(i * (self.frame_count - 1) / 4) for i in range(1, 4))
        if self.initial.mode == "features":
            hold = self.frame_count // len(FEATURES)
            indices.update((hold - 1, hold, 2 * hold - 1, 2 * hold))
        return tuple(sorted(indices))
