"""CPU-only preparation for later native-profile acceptance cases."""

import json
import subprocess
import sys

import pytest

from media.acceptance import (
    AP_POSITIONS_UM,
    CAMERAS,
    DRAW_ORDERS,
    REQUIRED_NATIVE_MODES,
    make_cases,
)


def test_case_matrix_is_complete_json_safe_and_explicitly_pending(data):
    report = make_cases(data)
    assert report["schema_version"] == "ephys-atlas-acceptance-v1"
    assert report["status"] == "pending-native-profile"
    assert report["required_native_modes"] == list(REQUIRED_NATIVE_MODES)
    assert len(report["cases"]) == 72
    assert len({case["case_id"] for case in report["cases"]}) == 72
    assert {(case["mode"], case["feature"]) for case in report["cases"]} == {
        ("features", "rms_lf"),
        ("features", "rms_ap"),
        ("features", "spike_amplitude"),
        ("sweep", "rms_lf"),
    }
    assert {case["requested_ap_um"] for case in report["cases"]} == set(AP_POSITIONS_UM)
    assert {case["camera"] for case in report["cases"]} == set(CAMERAS)
    assert {case["draw_order"] for case in report["cases"]} == set(DRAW_ORDERS)
    json.dumps(report)


def test_scientific_hashes_and_alpha_counts_ignore_draw_order(data):
    report = make_cases(data)
    keyed = {}
    for case in report["cases"]:
        key = (
            case["mode"],
            case["feature"],
            case["requested_ap_um"],
            case["camera"],
        )
        keyed.setdefault(key, []).append(case)
        assert case["actual_ap_um"] == case["state"]["ap_um"]
        assert len(case["slice_shape"]) == 3 and case["slice_shape"][-1] == 4
        pixels = case["slice_shape"][0] * case["slice_shape"][1]
        assert (
            case["opaque_pixel_count"]
            + case["transparent_pixel_count"]
            + case["partial_alpha_pixel_count"]
            == pixels
        )
        assert len(case["channel_rgba_sha256"]) == 64
        assert len(case["slice_rgba_sha256"]) == 64
        assert len(case["plane_corners_sha256"]) == 64
    assert all(len(group) == 2 for group in keyed.values())
    for group in keyed.values():
        assert group[0]["draw_order"] != group[1]["draw_order"]
        assert group[0]["channel_rgba_sha256"] == group[1]["channel_rgba_sha256"]
        assert group[0]["slice_rgba_sha256"] == group[1]["slice_rgba_sha256"]
        assert group[0]["plane_corners_sha256"] == group[1]["plane_corners_sha256"]
        assert group[0]["draw_order_comparison"] == "pending-native-capture"


def test_cli_writes_new_report_and_never_overwrites(tmp_path, monkeypatch, data):
    import media.acceptance as acceptance

    bundle = tmp_path / "bundle.json"
    bundle.write_text("fixture")
    output = tmp_path / "cases.json"
    monkeypatch.setattr(acceptance, "load_bundle", lambda path: data)
    monkeypatch.setattr(acceptance, "sha256", lambda path: "a" * 64)
    monkeypatch.setattr(acceptance, "code_receipt", lambda path: {"files": {}})
    acceptance.main(["--bundle", str(bundle), "--output", str(output)])
    saved = json.loads(output.read_text())
    assert saved["bundle_manifest_sha256"] == "a" * 64
    assert saved["code"] == {"files": {}}
    with pytest.raises(SystemExit):
        acceptance.main(["--bundle", str(bundle), "--output", str(output)])
    assert json.loads(output.read_text()) == saved


def test_import_does_not_load_native_renderer_or_bindings():
    source_root = str(__import__("pathlib").Path(__file__).parents[2])
    code = (
        "import sys; import media.acceptance; "
        "assert 'media.renderer' not in sys.modules; "
        "assert 'datoviz' not in sys.modules; "
        "assert 'ibl_datoviz' not in sys.modules"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": source_root},
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
