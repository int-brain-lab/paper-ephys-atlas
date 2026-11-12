"""CPU checks for slice orientation, exact color retention and native cleanup."""

import ctypes
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from media.renderer import (
    MediaRenderer,
    UV,
    scale_labels,
    slice_quad,
    with_opacity,
)


def test_amplitude_tick_labels_preserve_signed_scalar_domain():
    frame = SimpleNamespace(
        feature="spike_amplitude",
        color_range=(-20e-6, 80e-6),
        label="Spike amplitude",
        unit="V",
    )
    values, labels, title = scale_labels(frame)
    np.testing.assert_allclose(values, [-20e-6, 5e-6, 30e-6, 55e-6, 80e-6])
    assert labels == ["-20.0", "5.0", "30.0", "55.0", "80.0"]
    assert title == "Spike amplitude (µV)"


def test_slice_orientation_and_physical_aspect():
    corners = np.array([[0, 0, 3], [0, 0, 0], [6, 0, 3], [6, 0, 0]])
    quad = slice_quad(corners)
    assert quad[0, 1] > quad[1, 1]  # image row zero is dorsal/top
    assert quad[0, 0] < quad[2, 0]  # image column zero is left
    assert quad[2, 0] - quad[0, 0] == pytest.approx(6)
    assert quad[0, 1] - quad[1, 1] == pytest.approx(3)
    np.testing.assert_array_equal(UV, [[0, 0], [0, 1], [1, 0], [1, 1]])
    with pytest.raises(ValueError):
        slice_quad(np.zeros((4, 3)))


def test_opacity_preserves_scalar_rgb_and_missing_pixels():
    original = np.array([[[11, 24, 253, 255], [19, 25, 12, 0]]], np.uint8)
    rgba = with_opacity(original, 0.5)
    np.testing.assert_array_equal(rgba[..., :3], original[..., :3])
    np.testing.assert_array_equal(rgba[..., 3], [[128, 0]])
    assert original[0, 0, 3] == 255


def test_run_cleans_scene_when_app_creation_fails(monkeypatch):
    events = []
    fake = SimpleNamespace(
        dvz_app=lambda scene: None,
        dvz_scene_destroy=lambda scene: events.append(("destroy", scene)),
    )
    monkeypatch.setitem(sys.modules, "datoviz", fake)
    renderer = MediaRenderer(None)

    def prepare():
        renderer.scene = "scene"
        return "figure"

    monkeypatch.setattr(renderer, "_prepare", prepare)
    with pytest.raises(RuntimeError, match="app returned no handle"):
        renderer.run()
    assert events == [("destroy", "scene")]
    assert renderer.scene is None


def test_callback_error_stops_native_loop_and_keeps_exception():
    events = []
    renderer = MediaRenderer(None)
    renderer.app = "app"
    renderer.dvz = SimpleNamespace(dvz_app_stop=lambda app: events.append(app))
    error = ValueError("bad scientific input")

    def fail():
        raise error

    renderer._guard(fail)()
    assert events == ["app"]
    assert renderer._error is error


def test_orbit_updates_do_not_upload_dense_arrays_or_slice_again():
    frame = SimpleNamespace(
        channel_colors=np.zeros((3, 4), np.uint8),
        slice_rgba=np.zeros((2, 2, 4), np.uint8),
        ap_um=100,
        plane_corners_um=np.zeros((4, 3)),
        feature="rms_lf",
    )
    state = SimpleNamespace(
        point_size_px=2,
        brain_opacity=0.1,
        plane_opacity=0.5,
        orbit_degrees=90,
        camera_eye=(2.6, 2.2, 2.8),
        camera_up=(0, 0, 1),
    )
    renderer = MediaRenderer(SimpleNamespace(state=state, frame=lambda: frame))
    renderer._last_frame = frame
    renderer._last_point_size = 2
    renderer._last_brain_opacity = 0.1
    renderer._last_plane_opacity = 0.5
    renderer._last_camera = (state.camera_eye, state.camera_up)
    renderer.right = True
    # No backend methods exist: any unnecessary upload would fail this check.
    renderer.dvz = SimpleNamespace()
    renderer.update()


def test_panel_rectangles_use_normalized_figure_coordinates():
    class Descriptor(ctypes.Structure):
        _fields_ = [(key, ctypes.c_float) for key in ("x", "y", "width", "height")]

    rectangles = []

    def panel(_figure, pointer):
        desc = ctypes.cast(pointer, ctypes.POINTER(Descriptor)).contents
        rectangles.append((desc.x, desc.y, desc.width, desc.height))
        return "panel"

    renderer = MediaRenderer(None, width=1280, height=720)
    renderer.dvz = SimpleNamespace(
        dvz_panel_desc=Descriptor,
        dvz_panel=panel,
        DvzColor=lambda *args: args,
        dvz_panel_set_background_color=lambda *args: 0,
    )
    renderer._panel("figure", 0, 0.5)
    renderer._panel("figure", 0.5, 0.5)
    np.testing.assert_allclose(
        rectangles, [(0, 148 / 720, 0.5, 540 / 720), (0.5, 148 / 720, 0.5, 540 / 720)]
    )


def test_native_slice_fitting_preserves_aspect_after_plot_resize():
    class Descriptor(ctypes.Structure):
        _fields_ = [
            ("mode", ctypes.c_int),
            ("aspect", ctypes.c_int),
            ("padding", ctypes.c_double),
            ("domain_x", ctypes.c_double * 2),
            ("domain_y", ctypes.c_double * 2),
            ("has_domain_x", ctypes.c_bool),
            ("has_domain_y", ctypes.c_bool),
        ]

    snapshots = []

    def fit(_panel, pointer):
        desc = ctypes.cast(pointer, ctypes.POINTER(Descriptor)).contents
        snapshots.append(
            (desc.mode, desc.aspect, tuple(desc.domain_x), tuple(desc.domain_y))
        )
        return 0

    renderer = MediaRenderer(None)
    renderer.right = "panel"
    renderer.dvz = SimpleNamespace(
        dvz_panel_view2d_desc=Descriptor,
        DVZ_PANEL_VIEW2D_CONTAIN=1,
        DVZ_PANEL_VIEW2D_ASPECT_EQUAL=2,
        dvz_panel_set_view2d=fit,
    )
    corners = [[0, 0, 3], [0, 0, 0], [6, 0, 3], [6, 0, 0]]
    renderer._fit_slice(slice_quad(corners))
    assert snapshots == [(1, 2, (-3, 3), (-1.5, 1.5))]


def test_play_after_idle_starts_without_advancing_through_idle_interval():
    renderer = MediaRenderer(None)
    assert renderer._frame_delta(10) == 0
    assert renderer._frame_delta(10.25) == pytest.approx(0.25)
    # GUI changes, including Play, reset the clock alongside controller anchor.
    renderer._clock_time = None
    assert renderer._frame_delta(3600) == 0
    assert renderer._frame_delta(3600.1) == pytest.approx(0.1)


def test_release_invalidates_style_caches_before_another_scene():
    renderer = MediaRenderer(None)
    renderer._last_point_size = 2
    renderer._last_brain_opacity = 0.08
    renderer._last_plane_opacity = 0.65
    renderer._release_resources()
    assert renderer._last_point_size is None
    assert renderer._last_brain_opacity is None
    assert renderer._last_plane_opacity is None


@pytest.mark.parametrize(
    "profile,spatial,alpha,depth",
    [
        ("legacy-preview", True, "blended", "overlay"),
        ("shared-wboit", True, "wboit", "physical"),
        ("plane-depth-cutout", True, "mask", "physical"),
        ("shared-wboit", False, "blended", "overlay"),
    ],
)
def test_explicit_plane_profiles_do_not_fall_back(
    monkeypatch, profile, spatial, alpha, depth
):
    options = []

    def visual(*args, **kwargs):
        options.append(kwargs)
        return object()

    monkeypatch.setitem(
        sys.modules,
        "ibl_datoviz",
        SimpleNamespace(
            SampledPlane=SimpleNamespace(from_arrays=lambda *args: args),
            SampledPlaneVisual=visual,
        ),
    )
    renderer = MediaRenderer(None, render_profile=profile)
    renderer.dvz = object()
    renderer.mesh = SimpleNamespace(normalize_points=lambda a: a)
    renderer._image("panel", np.zeros((4, 3)), np.zeros((2, 2, 4)), spatial=spatial)
    assert options[0]["alpha_mode"] == alpha
    assert options[0]["depth_policy"] == depth
    assert len(renderer._components) == 1


def test_upload_owns_immutable_storage_and_rejects_unknown_profile():
    with pytest.raises(ValueError, match="profile"):
        MediaRenderer(None, render_profile="auto-fallback")
    renderer = MediaRenderer(None)
    renderer.dvz = SimpleNamespace(dvz_visual_set_data=lambda *args: 0)
    source = np.arange(12).reshape(4, 3)
    renderer._data("visual", "position", source)
    saved = renderer._arrays[(id("visual"), "position")]
    source[:] = -1
    assert saved.flags.owndata and not saved.flags.writeable
    assert saved[0, 0] == 0


def test_worst_feature_scale_lane_is_sized_once(data):
    from media.renderer import fixed_scale_layout
    from media.controller import DemoController, DemoState

    width, reserve = fixed_scale_layout(data.ranges)
    for feature in FEATURES_FOR_TEST:
        frame = DemoController(data, DemoState(feature=feature)).frame()
        _, labels, _ = scale_labels(frame)
        assert all(len(label) <= width for label in labels)
        assert 12 + 20 + 6 + 6 + 7.2 * width + 8 + 16 < reserve
        assert len({len(label.ljust(width)) for label in labels}) == 1


FEATURES_FOR_TEST = ("rms_lf", "rms_ap", "spike_amplitude")


def test_camera_fit_contains_every_point_over_the_full_orbit():
    from media.renderer import fit_camera

    points = np.array(
        [[-0.9, -0.4, -0.3], [0.7, 0.6, 0.9], [0.2, -0.8, 0.6], [-0.3, 0.3, -1.1]]
    )
    plot = {"width": 1000, "height": 800}
    fit = fit_camera(points, plot, (1.69, 1.43, 1.82), orbit=True, clearance=64)
    centered = points - fit["target"]
    initial = np.array([1.69, 1.43, 1.82])
    initial /= np.linalg.norm(initial)
    for angle in range(360):
        a = np.deg2rad(angle)
        e = np.array(
            [
                np.cos(a) * initial[0] - np.sin(a) * initial[1],
                np.sin(a) * initial[0] + np.cos(a) * initial[1],
                initial[2],
            ]
        )
        right = np.cross([0, 0, 1], e)
        right /= np.linalg.norm(right)
        up = np.cross(e, right)
        depth = fit["distance"] - centered @ e
        xy = np.column_stack((centered @ right, centered @ up)) / depth[:, None]
        xy /= np.array([np.tan(0.33) * 1000 / 800, np.tan(0.33)])
        pixels = (xy + 1) * np.array([500, 400])
        assert np.all(pixels >= 64)
        assert np.all(pixels <= np.array([936, 736]))


def test_design_rails_and_native_legend_stay_separate_at_both_sizes():
    from media.renderer import design_geometry

    for width, height in ((1280, 720), (2560, 1440)):
        scale = height / 720
        feature = design_geometry(width, height, "features")
        sweep = design_geometry(width, height, "sweep")
        assert feature["legend"] == sweep["legend"]
        assert sweep["plots"]["scene"]["width"] == sweep["plots"]["prediction"]["width"]
        for design in (feature, sweep):
            for rect in design["plots"].values():
                assert rect["x"] >= 28 * scale
                assert rect["x"] + rect["width"] <= design["legend"]["x"] - 24 * scale
                assert (
                    rect["y"] + rect["height"]
                    == height - (132 if design is sweep else 32) * scale
                )
