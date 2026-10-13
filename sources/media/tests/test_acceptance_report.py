"""Report evidence and failure handling must not imply native acceptance."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

import media.acceptance as acceptance
import media.acceptance_report as runner
from media.data import sha256


@pytest.fixture
def report_inputs(data, tmp_path, monkeypatch):
    monkeypatch.setattr(acceptance, "AP_POSITIONS_UM", (150.0, 100.0, 0.0))
    data.provenance = {"release": "synthetic-test-only", "source_sha256": "a" * 64}
    bundle = tmp_path / "manifest.json"
    bundle.write_text('{"fixture": "synthetic-test-only"}\n')
    return data, bundle, tmp_path / "report"


def test_report_retains_provenance_aliases_hashes_and_pending_profiles(report_inputs):
    data, bundle, output = report_inputs
    path = runner.run_report(data, bundle, output, dpi=50)
    report = json.loads(path.read_text())
    assert report["status"] == "pending-native-profile"
    assert report["native_rendering"] is False
    assert report["scientific_provenance"] == data.provenance
    assert report["bundle_manifest_sha256"] == sha256(bundle)
    assert "acceptance_report.py" in report["code"]["files"]
    assert len(report["cases"]) == 72
    assert len(report["references"]) == 12
    assert len(report["contact_sheets"]) == 2
    by_id = {item["reference_id"]: item for item in report["references"]}
    for case in report["cases"]:
        reference = by_id[case["reference_id"]]
        assert case["case_id"] in reference["case_ids"]
        assert reference["slice_rgba_sha256"] == case["slice_rgba_sha256"]
        assert case["results"]["cpu-reference"]["status"] == "reference-complete"
        assert case["draw_order_comparison"] == "pending-native-capture"
        for profile in acceptance.REQUIRED_NATIVE_MODES:
            assert case["results"][profile] == {
                "status": "pending-unsupported-profile",
                "native_capture": None,
            }
    assert all(len(reference["case_ids"]) == 6 for reference in by_id.values())
    for artifact in (
        *report["references"],
        *report["contact_sheets"],
        report["gallery"],
        report["review"],
    ):
        assert sha256(output / artifact["path"]) == artifact["sha256"]
    review = (output / "report.md").read_text()
    assert "Camera poses and draw orders are case inputs only" in review
    assert "shared-wboit" in review and "plane-depth-cutout" in review


@pytest.mark.parametrize("profile", acceptance.REQUIRED_NATIVE_MODES)
def test_requested_native_profile_writes_pending_evidence_and_exits_two(
    report_inputs, monkeypatch, profile
):
    data, bundle, output = report_inputs
    monkeypatch.setattr(runner, "load_bundle", lambda _: data)
    with pytest.raises(SystemExit) as error:
        runner.main(
            [
                "--bundle",
                str(bundle),
                "--output",
                str(output),
                "--profile",
                profile,
                "--dpi",
                "50",
            ]
        )
    assert error.value.code == 2
    report = json.loads((output / "report.json").read_text())
    assert report["requested_profile"] == profile
    assert report["requested_profile_status"] == "pending-unsupported-profile"
    assert report["native_rendering"] is False


def test_existing_destination_is_preserved(report_inputs):
    data, bundle, output = report_inputs
    output.mkdir()
    marker = output / "report.json"
    marker.write_text("existing evidence")
    with pytest.raises(FileExistsError):
        runner.run_report(data, bundle, output, dpi=50)
    assert marker.read_text() == "existing evidence"
    assert list(output.iterdir()) == [marker]


def test_reference_mismatch_fails_before_writing(report_inputs, monkeypatch):
    data, bundle, output = report_inputs
    original = runner.make_cases

    def broken_matrix(data):
        matrix = original(data)
        matrix["cases"][0]["slice_rgba_sha256"] = "0" * 64
        return matrix

    monkeypatch.setattr(runner, "make_cases", broken_matrix)
    with pytest.raises(RuntimeError, match="slice reference differs"):
        runner.run_report(data, bundle, output, dpi=50)
    assert not output.exists()


@pytest.mark.parametrize("changed", ("bundle", "code", "image"))
def test_changed_inputs_or_outputs_leave_no_success_receipt(
    report_inputs, monkeypatch, changed
):
    data, bundle, output = report_inputs
    original = runner.export_gallery
    source_calls = []

    def source_receipt(_):
        source_calls.append(None)
        return {"files": {"runner.py": str(len(source_calls))}}

    def mutate_after_gallery(*args, **kwargs):
        path = original(*args, **kwargs)
        if changed == "bundle":
            bundle.write_text("changed manifest")
        elif changed == "image":
            record = json.loads(path.read_text())["slices"][0]
            (path.parent / record["path"]).write_bytes(b"changed image")
        return path

    monkeypatch.setattr(runner, "export_gallery", mutate_after_gallery)
    if changed == "code":
        monkeypatch.setattr(runner, "code_receipt", source_receipt)
    with pytest.raises(RuntimeError, match="changed"):
        runner.run_report(data, bundle, output, dpi=50)
    assert not (output / "report.json").exists()
    assert not (output / "report.md").exists()


def test_import_and_help_do_not_load_native_bindings():
    source_root = str(Path(__file__).parents[2])
    script = (
        "import sys; import media.acceptance_report; "
        "assert 'datoviz' not in sys.modules; "
        "assert 'ibl_datoviz' not in sys.modules; "
        "assert 'media.renderer' not in sys.modules; "
        "media.acceptance_report.main(['--help'])"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        env={"PYTHONPATH": source_root},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "shared-wboit" in result.stdout
