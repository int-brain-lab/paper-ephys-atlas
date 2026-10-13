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
