"""Shared asymmetric synthetic anatomy for CPU scientific checks."""

from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def data():
    anatomy_affine = np.array(
        [[0, 50, 0, -50], [-50, 0, 0, 150], [0, 0, -50, 25], [0, 0, 0, 1]], dtype=float
    )
    prediction_affine = anatomy_affine[:, [1, 0, 2, 3]]
    annotation = np.ones((4, 3, 2), dtype=np.uint16)
    annotation[:, 0, :] = 2
    annotation[:, 2, 1] = 0
    prediction = np.arange(24, dtype=np.float32).reshape(3, 4, 2) - 100
    prediction[2, :, 1] = 0
    return SimpleNamespace(
        positions_um=np.array(
            [[-50, 100, 25], [0, 150, -25], [50, 0, 25]], dtype=np.float32
        ),
        values={
            "rms_lf": np.array([-90.0, -95.0, np.nan]),
            "rms_ap": np.array([-100.0, -95.0, -90.0]),
            "spike_amplitude": np.array([-1e-5, 5e-5, 1e-4]),
        },
        regional_ids=np.array([-10]),
        regional_values={
            "rms_lf": np.array([-90.0]),
            "rms_ap": np.array([-95.0]),
            "spike_amplitude": np.array([5e-5]),
        },
        annotation=annotation,
        annotation_ids=np.array([0, 10, -10]),
        anatomy_affine=anatomy_affine,
        prediction=prediction,
        prediction_affine=prediction_affine,
        ranges={
            "rms_lf": (-100, -80),
            "rms_ap": (-105, -85),
            "spike_amplitude": (-1e-5, 1e-4),
        },
        palette=np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1),
    )
