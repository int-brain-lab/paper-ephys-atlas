"""Presentation composition preserves exact scientific capture pixels."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image, ImageDraw

from media.captions import annotate_frame, compose_colorbar_text
from media.controller import DemoController, DemoState
from media.presentation import HEADER_HEIGHT_720
from media.renderer import scale_labels


def capture_layout(scale, mode="features"):
    def rect(x, y, width, height):
        return dict(
            zip(
                ("x", "y", "width", "height"),
                [v * scale for v in (x, y, width, height)],
            )
        )

    return {
        "plots": {
            "scene": rect(28, 148, 528, 440 if mode == "sweep" else 540),
            "prediction": rect(580, 148, 528, 440 if mode == "sweep" else 540),
        },
        "legend": rect(1132, 196, 16, 400),
    }


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("mode", ["features", "sweep"])
def test_caption_composition_preserves_science_and_ramp(data, scale, mode):
    rng = np.random.default_rng(42)
    original = rng.integers(0, 256, (720 * scale, 1280 * scale, 4), dtype=np.uint8)
    saved = original.copy()
    frame = DemoController(data, DemoState(mode=mode, ap_um=100)).frame()
    layout = capture_layout(scale, mode)
    composed = annotate_frame(original, frame, mode, layout)
    np.testing.assert_array_equal(original, saved)
    for rect in [*layout["plots"].values(), layout["legend"]]:
        x, y, w, h = (rect[k] for k in ("x", "y", "width", "height"))
        np.testing.assert_array_equal(
            composed[y : y + h, x : x + w], original[y : y + h, x : x + w]
        )
    # No edits outside the reserved header, footer and legend text gutter.
    allowed = np.zeros(original.shape[:2], bool)
    allowed[: HEADER_HEIGHT_720 * scale] = True
    if mode == "sweep":
        allowed[688 * scale :] = True
        allowed[588 * scale : 688 * scale, 580 * scale : 1108 * scale] = True
    allowed[148 * scale : 688 * scale, 1116 * scale :] = True
    np.testing.assert_array_equal(composed[~allowed], original[~allowed])


def test_layout_free_preview_only_composes_reserved_header(data):
    original = np.full((720, 1280, 4), 247, np.uint8)
    frame = DemoController(data, DemoState()).frame()
    output = annotate_frame(original, frame, "features")
    np.testing.assert_array_equal(
        output[HEADER_HEIGHT_720:], original[HEADER_HEIGHT_720:]
    )
    assert np.any(output[:HEADER_HEIGHT_720, :, :3] != 255)


def test_feature_title_is_plain_and_fixed_above_science(data):
    rgba = np.full((1440, 2560, 4), 255, np.uint8)
    outputs = [
        annotate_frame(
            rgba, DemoController(data, DemoState(feature=f)).frame(), "features"
        )
        for f in ("rms_lf", "rms_ap", "spike_amplitude")
    ]
    # Variable-length titles share a baseline and do not move the brand or plots.
    for output in outputs[1:]:
        np.testing.assert_array_equal(output[:200], outputs[0][:200])
        np.testing.assert_array_equal(output[296:], outputs[0][296:])


def test_exact_scale_labels_and_units_are_composed(data):
    image = Image.new("RGBA", (2560, 1440), "white")
    for feature in ("rms_lf", "rms_ap", "spike_amplitude"):
        frame = DemoController(data, DemoState(feature=feature)).frame()
        _, expected, title = scale_labels(frame)
        real_text = ImageDraw.ImageDraw.text
        labels = []

        def record(draw, xy, text, *args, **kwargs):
            labels.append(text)
            return real_text(draw, xy, text, *args, **kwargs)

        with patch.object(ImageDraw.ImageDraw, "text", record):
            compose_colorbar_text(image, frame, capture_layout(2))
        assert labels[1:] == expected
        assert labels[0] == title.rsplit(" (", 1)[1].removesuffix(")")


def test_ap_uses_true_minus_and_heads_follow_native_plot_x(data):
    rgba = np.full((720, 1280, 4), 255, np.uint8)
    frame = replace(DemoController(data, DemoState(mode="sweep")).frame(), ap_um=-100)
    layout = capture_layout(1, "sweep")
    real_text = ImageDraw.ImageDraw.text
    labels = {}

    def record(draw, xy, text, *args, **kwargs):
        labels[text] = xy
        return real_text(draw, xy, text, *args, **kwargs)

    with patch.object(ImageDraw.ImageDraw, "text", record):
        annotate_frame(rgba, frame, "sweep", layout)
    assert "AP −0.10 mm" in labels
    for text, plot in (("Recorded", "scene"), ("Predicted", "prediction")):
        rect = layout["plots"][plot]
        assert labels[text][0] == rect["x"] + rect["width"] / 2
    assert labels["LF RMS"][0] == (28 + 580 + 528) / 2
    assert labels["AP −0.10 mm"][1] == 640
    assert set(labels) == {
        "Ephys Atlas",
        "LF RMS",
        "Recorded",
        "Predicted",
        "AP −0.10 mm",
        *scale_labels(frame)[1],
        scale_labels(frame)[2].rsplit(" (", 1)[1].removesuffix(")"),
    }


def test_unknown_mode_is_rejected(data):
    frame = DemoController(data, DemoState()).frame()
    with pytest.raises(ValueError, match="unknown caption mode"):
        annotate_frame(np.zeros((720, 1280, 4), np.uint8), frame, "unknown")


def test_native_gutter_glyphs_are_erased_around_untouched_ramp(data):
    original = np.full((720, 1280, 4), (12, 34, 56, 255), np.uint8)
    frame = DemoController(data, DemoState()).frame()
    composed = annotate_frame(original, frame, "features", capture_layout(1))
    for x, y in ((1118, 300), (1142, 180), (1250, 400), (1142, 650)):
        np.testing.assert_array_equal(composed[y, x], [255, 255, 255, 255])
    np.testing.assert_array_equal(
        composed[196:596, 1132:1148], original[196:596, 1132:1148]
    )


@pytest.mark.parametrize("scale", [1, 2])
def test_ap_static_letters_do_not_move_when_digits_change(data, scale):
    from media.presentation import font

    original = np.full((720 * scale, 1280 * scale, 4), 255, np.uint8)
    frame = DemoController(data, DemoState(mode="sweep")).frame()
    face = font(26 * scale)
    center = (580 + 528 / 2) * scale
    prefix_width = round(face.getlength("AP", features=["tnum"]))
    suffix_width = round(face.getlength("mm", features=["tnum"]))
    first = None
    # 9/6 and rounded digits have different ink overshoots from flat capitals.
    for ap_um in (5400, 4950, 4100, 3950, 2900, 1000, 950, 0, -50, -1950, -7750):
        label = f"AP {ap_um / 1000:+.2f} mm".replace("-", "−")
        left = round(center - face.getlength(label, features=["tnum"]) / 2)
        right = round(left + face.getlength(label, features=["tnum"]))
        image = annotate_frame(
            original,
            replace(frame, ap_um=ap_um),
            "sweep",
            capture_layout(scale, "sweep"),
        )
        region = image[588 * scale : 688 * scale]
        static = (
            region[:, left : left + prefix_width],
            region[:, right - suffix_width : right],
        )
        assert np.any(static[0][..., :3] < 200)
        if first is None:
            first = static
        else:
            for actual, expected in zip(static, first):
                np.testing.assert_array_equal(actual, expected)
