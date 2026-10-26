import numpy as np
import pytest

from media.transparency_analysis import compare, components, unique_comparisons


def test_known_deltas_roi_and_alpha():
    a = np.zeros((4, 5, 4), np.uint8)
    b = a.copy()
    b[1, 2] = [1, 2, 6, 0]
    b[2, 3] = [0, 0, 4, 1]
    b[0, 0, 3] = 3
    r = compare(a, b, [1, 1, 5, 4])
    assert r["full"]["rgb_counts_gt"] == {"0": 2, "1": 2, "2": 2, "4": 1}
    assert r["full"]["absolute_channel_sum_rgba"] == [1, 2, 10, 4]
    assert r["full"]["alpha_max"] == 3
    assert r["scene_roi"]["alpha_max"] == 1
    assert r["outside_roi"]["alpha_changed"] == 1
    assert r["bbox_gt1_xyxy_exclusive"] == [2, 1, 4, 3]
    assert r["centroid_gt1_xy"] == [2.5, 1.5]
    assert r["components_gt1"][0]["pixels"] == 2
    assert r["top_pixels"][0]["x"] == 2
    assert r["full"]["mean_max_rgb_changed"] == 5
    assert r["full"]["mean_max_rgb_whole"] == 0.5
    assert not r["strict_rgba8_delta_le1"]


def test_exact_and_single_lsb_are_not_identical():
    a = np.zeros((2, 3, 4), np.uint8)
    assert compare(a, a)["bbox_gt1_xyxy_exclusive"] is None
    b = a + 1
    r = compare(a, b)
    assert r["strict_rgba8_delta_le1"]
    assert r["full"]["rgb_counts_gt"]["0"] == 6
    assert r["full"]["rgb_counts_gt"]["1"] == 0


def test_unsigned_subtraction_and_components():
    a = np.full((1, 1, 4), 255, np.uint8)
    assert compare(a, a * 0)["full"]["rgb_max"] == 255
    assert components(np.eye(3, dtype=bool))[0]["pixels"] == 3


@pytest.mark.parametrize(
    "roi", [[0, 0, 0, 1], [-1, 0, 1, 1], [0, 0, 4, 4], [0.0, 0, 1, 1]]
)
def test_bad_roi(roi):
    a = np.zeros((2, 2, 4), np.uint8)
    with pytest.raises(ValueError):
        compare(a, a, roi)


def test_invalid_shape_dtype():
    a = np.zeros((2, 2, 4), np.uint8)
    with pytest.raises(ValueError):
        compare(a, a.astype(float))


def test_duplicate_pair_groups_preserve_ids_and_direction():
    records = [
        {"id": str(i), "rgba_hashes": h}
        for i, h in enumerate([["a", "b"], ["a", "b"], ["b", "a"]])
    ]
    assert unique_comparisons(records) == [["0", "1"], ["2"]]


def test_float32_plot_roundoff_does_not_add_pixel():
    from media.transparency_capture import roi_for

    assert roi_for(
        {
            "plots": {
                "scene": {
                    "x": 0.0,
                    "y": 192.00001525878906,
                    "width": 1280.0,
                    "height": 1248.0,
                }
            }
        }
    ) == [0, 192, 1280, 1440]


def test_outside_region_denominator():
    a = np.zeros((4, 4, 4), np.uint8)
    r = compare(a, a, [1, 1, 3, 3])
    assert r["scene_roi"]["pixels"] == 4
    assert r["outside_roi"]["pixels"] == 12


def test_explicit_ablation_selection_is_exact():
    from media.transparency_capture import select_ablations

    records = [{"id": "one"}, {"id": "two"}]
    assert select_ablations(records, ["two"]) == [records[1]]
    with pytest.raises(ValueError):
        select_ablations(records, ["missing"])


def test_channel_histograms_and_empty_outside():
    a = np.zeros((2, 2, 4), np.uint8)
    b = a.copy()
    b[0, 0] = [6, 0, 0, 1]
    r = compare(a, b)
    assert r["full"]["absolute_channel_histograms_rgba"][0] == {"0": 3, "6": 1}
    assert r["outside_roi"]["pixels"] == 0
