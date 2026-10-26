"""Layout checks must cover resolved native rectangles and projection, not text."""

from copy import deepcopy

import pytest

from media.presentation_check import validate_layouts


@pytest.mark.parametrize(
    "key", ["plots", "model_matrix", "projection_matrix", "colorbar_reserve_px"]
)
def test_rejects_resolved_layout_movement(key):
    first = {
        "plots": {"scene": {"x": 32, "y": 128, "width": 1056, "height": 560}},
        "model_matrix": [[1]],
        "projection_matrix": [[2]],
        "view_matrix": [[3]],
        "colorbar_reserve_px": 160,
    }
    assert validate_layouts([first, deepcopy(first)]) == first["plots"]
    changed = deepcopy(first)
    changed[key] = None
    with pytest.raises(ValueError, match=key):
        validate_layouts([first, changed])


def test_orbit_is_allowed_but_empty_plot_is_not():
    layout = {
        "plots": {"scene": {"width": 0, "height": 1}},
        "model_matrix": [],
        "projection_matrix": [],
        "colorbar_reserve_px": 160,
    }
    with pytest.raises(ValueError, match="empty"):
        validate_layouts([layout])
