"""Scientific alignment tests on deliberately asymmetric synthetic anatomy."""

import numpy as np
import pytest

from media.controller import DemoController, DemoState, scalar_rgba


def test_palette_rounding_clipping_and_missing():
    palette = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    colors = scalar_rgba(np.array([-1, 0, 0.5, 1, 2, np.nan]), palette, (0, 1))
    assert colors[:, 0].tolist() == [0, 0, 128, 255, 255, 0]
    assert colors[:, 3].tolist() == [255, 255, 255, 255, 255, 0]


def test_float32_artifacts_normalize_in_website_double_precision():
    palette = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    # Just below the half-byte threshold as a float32 artifact: float32
    # normalization rounds to the threshold before the palette interpolation.
    values = np.array([0.3], dtype=np.float32)
    color_range = (0, 0.6 + 1e-7)
    expected = int(np.floor(float(values[0]) / color_range[1] * 255 + 0.5))
    assert scalar_rgba(values, palette, color_range)[0, 0] == expected


def test_bilateral_regions_share_mean_and_void_is_transparent(data):
    frame = DemoController(data, DemoState(ap_um=100)).frame()
    assert frame.slice_rgba.shape == (2, 3, 4)
    np.testing.assert_array_equal(frame.slice_rgba[:, 0], frame.slice_rgba[:, 1])
    assert frame.slice_rgba[1, 2, 3] == 0
    assert frame.slice_rgba[0, 0, 0] == 128


def test_voxel_edges_and_fixed_ap_plane(data):
    frame = DemoController(data, DemoState(ap_um=103)).frame()
    assert frame.ap_um == 100
    np.testing.assert_array_equal(frame.plane_corners_um[:, 1], [100] * 4)
    np.testing.assert_array_equal(frame.plane_corners_um[:, 0], [-75, -75, 75, 75])
    np.testing.assert_array_equal(frame.plane_corners_um[:, 2], [50, -50, 50, -50])


def test_sweep_slice_matches_plane_and_channel_distance(data):
    controller = DemoController(
        data, DemoState(mode="sweep", ap_um=103, fade_width_um=50)
    )
    frame = controller.frame()
    assert frame.ap_um == controller.state.ap_um == 100
    values = data.prediction[:, 1, :].T
    expected = scalar_rgba(
        np.where(values == 0, np.nan, values), data.palette, (-100, -80)
    )
    np.testing.assert_array_equal(frame.slice_rgba, expected)
    assert frame.channel_colors[:, 3].tolist() == [255, 155, 0]


def test_feature_cycle_preserves_anatomical_slice(data):
    controller = DemoController(
        data, DemoState(ap_um=100, playing=True, feature_hold_s=2)
    )
    controller.advance(2.5)
    assert controller.state.feature == "rms_ap"
    assert controller.frame().ap_um == 100
    controller.advance(2)
    assert controller.state.feature == "spike_amplitude"
    controller.advance(2)
    assert controller.state.feature == "rms_lf"


def test_subvoxel_sweep_motion_accumulates_and_reflects(data):
    controller = DemoController(
        data, DemoState(mode="sweep", ap_um=100, playing=True, sweep_speed_um_s=10)
    )
    for _ in range(30):
        controller.advance(0.1)
    assert controller.state.ap_um == 50
    controller.advance(22)
    assert controller.state.ap_um == 150


def test_orbit_keeps_owned_scientific_buffers(data):
    controller = DemoController(
        data, DemoState(ap_um=100, playing=True, feature_hold_s=100)
    )
    frame = controller.frame()
    controller.advance(0.1)
    assert controller.frame() is frame
    assert frame.channel_colors.flags.owndata
    assert frame.slice_rgba.flags.owndata


@pytest.mark.parametrize(
    "changes",
    [
        {"feature": "unknown"},
        {"fade_width_um": 0},
        {"ap_um": np.nan},
        {"brain_opacity": 2},
        {"mode": "sweep", "feature": "rms_ap"},
    ],
)
def test_invalid_states_fail_before_rendering(changes):
    with pytest.raises(ValueError):
        DemoState(**changes)


@pytest.mark.parametrize("feature", ["rms_lf", "rms_ap", "spike_amplitude"])
def test_feature_palettes_change_only_rgb_and_preserve_scientific_domain(data, feature):
    state = DemoState(feature=feature, ap_um=100)
    shared = DemoController(data, state).frame()
    controller = DemoController(data, state, palette_mode="feature")
    colored = controller.frame()
    assert colored.color_range == shared.color_range
    assert colored.ap_um == shared.ap_um
    np.testing.assert_array_equal(colored.plane_corners_um, shared.plane_corners_um)
    np.testing.assert_array_equal(
        colored.channel_colors[:, 3], shared.channel_colors[:, 3]
    )
    np.testing.assert_array_equal(colored.slice_rgba[..., 3], shared.slice_rgba[..., 3])
    palette = controller.palette_for_feature(feature)
    np.testing.assert_array_equal(
        colored.channel_colors,
        scalar_rgba(data.values[feature], palette, data.ranges[feature]),
    )
    if feature == "rms_lf":
        np.testing.assert_array_equal(colored.slice_rgba, shared.slice_rgba)
    else:
        assert not np.array_equal(
            colored.channel_colors[..., :3], shared.channel_colors[..., :3]
        )
        # A whole-region mean and a channel with the same value share exact RGB.
        finite = colored.slice_rgba[..., 3] > 0
        expected = scalar_rgba(
            data.regional_values[feature], palette, data.ranges[feature]
        )[0]
        np.testing.assert_array_equal(
            colored.slice_rgba[finite], np.tile(expected, (finite.sum(), 1))
        )
