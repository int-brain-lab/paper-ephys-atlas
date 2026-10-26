"""Preview captions preserve native pixels outside their small label area."""

import numpy as np

from media.captions import annotate_frame
from media.controller import DemoController, DemoState


def test_caption_composition_does_not_mutate_scientific_input(data):
    original = np.full((540, 960, 4), 255, np.uint8)
    saved = original.copy()
    frame = DemoController(data, DemoState(mode="sweep", ap_um=100)).frame()
    composed = annotate_frame(original, frame, "sweep")
    np.testing.assert_array_equal(original, saved)
    np.testing.assert_array_equal(composed[80:], original[80:])
    assert np.any(composed[:80, :480, :3] != 255)
    assert np.any(composed[:80, 480:, :3] != 255)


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
