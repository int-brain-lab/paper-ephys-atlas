"""Visual configuration cannot override scientific identity or world position."""

import json

import numpy as np
import pytest

from media.controller import DemoState
from media.presets import load_presets, load_preset, resolve_state, save_preset


@pytest.mark.parametrize("mode", ["features", "sweep"])
def test_named_styles_leave_scientific_and_timeline_defaults_intact(mode):
    styles = load_presets()
    assert len({tuple(style["camera_eye"]) for style in styles.values()}) == 3
    for name in styles:
        _, state = resolve_state(mode, preset=name)
        assert state.ap_um == -1200
        assert state.feature == "rms_lf"
        assert state.orbit_speed_deg_s == (0 if mode == "sweep" else 12)
        assert state.mode == mode


def test_explicit_cli_values_win_and_unsupplied_values_keep_preset():
    _, state = resolve_state(
        "features",
        preset="slice-first",
        point_size_px=4,
        brain_opacity=0,
        plane_opacity=None,
        ap_um=-700,
        feature="spike_amplitude",
    )
    assert state.point_size_px == 4
    assert state.brain_opacity == 0
    assert state.plane_opacity == 0.9
    assert state.ap_um == -700
    assert state.feature == "spike_amplitude"


def test_saved_style_roundtrip_does_not_capture_scientific_state(tmp_path):
    _, state = resolve_state(
        "features", preset="channels-first", feature="rms_ap", ap_um=-900
    )
    path = tmp_path / "custom style.json"
    save_preset(path, state, "my-style")
    name, loaded = resolve_state("sweep", preset_file=path, fade_width_um=300)
    assert name == "my-style"
    assert loaded.camera_eye == state.camera_eye
    assert loaded.point_size_px == state.point_size_px
    assert loaded.fade_width_um == 300
    assert loaded.feature == "rms_lf"
    assert loaded.ap_um == -1200
    with pytest.raises(FileExistsError):
        save_preset(path, state)


def test_presets_reject_scientific_fields_and_invalid_style(tmp_path):
    path = tmp_path / "style.json"
    style = load_presets()["balanced"]
    for changes in (
        {"feature": "rms_ap"},
        {"brain_opacity": 2},
        {"camera_eye": [0, 0, 1]},
    ):
        path.write_text(
            json.dumps(
                {"schema_version": 1, "name": "bad", "style": {**style, **changes}}
            )
        )
        with pytest.raises(ValueError):
            load_preset(path)


@pytest.mark.parametrize(
    "eye,up",
    [
        ((0, 0, 0), (0, 0, 1)),
        ((1, 0, 0), (0, 0, 0)),
        ((0, 0, 2), (0, 0, -1)),
        ((np.nan, 1, 2), (0, 0, 1)),
        ((1, 2), (0, 0, 1)),
        ((1, 2, 3), (0, np.inf, 1)),
    ],
)
def test_invalid_camera_rejected_before_native_loading(eye, up):
    with pytest.raises(ValueError, match="camera"):
        DemoState(camera_eye=eye, camera_up=up)


def test_camera_vectors_are_immutable_copies():
    eye = [3, 2, 1]
    state = DemoState(camera_eye=eye)
    eye[0] = 9
    assert state.camera_eye == (3, 2, 1)
