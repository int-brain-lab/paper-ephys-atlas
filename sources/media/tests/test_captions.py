"""Preview captions preserve native pixels outside their small label area."""

import numpy as np

from media.captions import annotate_frame
from media.controller import DemoController, DemoState


def test_caption_composition_does_not_mutate_scientific_input(data):
    original = np.full((720, 1280, 4), 255, np.uint8)
    saved = original.copy()
    frame = DemoController(data, DemoState(mode="sweep", ap_um=100)).frame()
    composed = annotate_frame(original, frame, "sweep")
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(composed[96:], original[96:])
    assert np.any(composed[:96, :640, :3] != 255)
    assert np.any(composed[:96, 640:, :3] != 255)


def test_fixed_title_area_and_direct_feature_cuts(data):
    from media.renderer import TITLE_HEIGHT_720
    from media.controller import DemoState

    rgba = np.full((720, 1280, 4), 247, np.uint8)
    outputs = []
    for feature in ("rms_lf", "rms_ap", "spike_amplitude"):
        frame = DemoController(data, DemoState(feature=feature)).frame()
        pixels = annotate_frame(rgba, frame, "features")
        np.testing.assert_array_equal(
            pixels[TITLE_HEIGHT_720:], rgba[TITLE_HEIGHT_720:]
        )
        # All titles start in the same 30px bold lane, scientific note below.
        assert np.any(pixels[12:42, 16:300, :3] < 100)
        assert np.all(pixels[42:55, :1000, :3] == 255)
        outputs.append(pixels)
    assert not np.array_equal(outputs[0][:42], outputs[1][:42])
    np.testing.assert_array_equal(outputs[0][55:], outputs[2][55:])


def test_retina_text_is_rasterized_at_double_size_and_scene_ramp_untouched(data):
    from PIL import ImageFont
    from media.renderer import colorbar_ramp

    frame = DemoController(data, DemoState(feature="spike_amplitude")).frame()
    rgba = np.full((1440, 2560, 4), 255, np.uint8)
    # Actual expected doubled viewport, not an approximate text-dependent fit.
    layout = {
        "plots": {"scene": {"x": 64, "y": 256, "width": 2112, "height": 1120}},
        "colorbar_label_characters": 6,
    }
    rgba[256:1376, 2200:2240, :3] = (50, 120, 200)
    original = rgba.copy()
    result = annotate_frame(rgba, frame, "features", layout)
    np.testing.assert_array_equal(rgba, original)
    np.testing.assert_array_equal(result[192:, :2200], original[192:, :2200])
    np.testing.assert_array_equal(
        colorbar_ramp(result, layout), colorbar_ramp(original, layout)
    )
    title_pixels = np.any(result[24:100, 32:1200, :3] < 100, axis=2)
    ys = np.where(title_pixels)[0]
    assert 50 <= ys.max() - ys.min() + 1 <= 60  # 60px bold glyph ink, not 30px
    # Middle tick label ink has a ~24px em, not native 12px.
    ink = np.any(result[800:835, 2264:2340, :3] < 100, axis=2)
    ys = np.where(ink)[0]
    assert 16 <= ys.max() - ys.min() + 1 <= 26
    font = ImageFont.truetype("DejaVuSans.ttf", 32)
    assert font.getlength("Spike amplitude (µV)") < 1120
