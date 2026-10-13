"""Validated MP4 export behavior with fake external tools."""

import hashlib
import json
from pathlib import Path

import pytest

from media import export


def capture(tmp_path, *, count=2, width=4, height=2, status="preview"):
    image = pytest.importorskip("PIL.Image")
    root = tmp_path / "capture"
    frames = root / "frames"
    frames.mkdir(parents=True)
    entries = []
    for index in range(count):
        path = frames / f"{index:06d}.png"
        image.new("RGB", (width, height), (index, 40, 90)).save(path)
        entries.append(
            {
                "index": index,
                "path": f"frames/{index:06d}.png",
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    manifest = {
        "schema_version": export.SCHEMA,
        "fps": 30,
        "width": width,
        "height": height,
        "frame_count": count,
        "frames": entries,
        "status": status,
    }
    (root / "capture.json").write_text(json.dumps(manifest))
    return root


def probe_stream(*, count=2, width=4, height=2, fps="30/1", duration="0.066667"):
    return {
        "codec_name": "h264",
        "pix_fmt": "yuv420p",
        "width": width,
        "height": height,
        "avg_frame_rate": fps,
        "duration": duration,
        "nb_read_frames": str(count),
        **export.COLOR,
    }


def fake_tools(monkeypatch, *, stream=None):
    monkeypatch.setattr(export.shutil, "which", lambda name: f"/tools/{name}")
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        if command[0].endswith("ffmpeg"):
            assert "-framerate" in command
            assert "-frames:v" in command
            Path(command[-1]).write_bytes(b"fake mp4")
            return export.subprocess.CompletedProcess(command, 0, "", "")
        payload = {"streams": [stream or probe_stream()]}
        return export.subprocess.CompletedProcess(command, 0, json.dumps(payload), "")

    monkeypatch.setattr(export.subprocess, "run", run)
    return calls


def test_validated_export_writes_receipt_and_preserves_preview_status(
    tmp_path, monkeypatch
):
    root = capture(tmp_path, status="preview")
    output = tmp_path / "result.mp4"
    calls = fake_tools(monkeypatch)

    receipt_path = export.export_video(root, output)

    receipt = json.loads(receipt_path.read_text())
    assert output.read_bytes() == b"fake mp4"
    assert receipt["status"] == "preview"
    assert receipt["settings"]["fps"] == 30
    assert receipt["settings"]["pixel_format"] == "yuv420p"
    assert receipt["checks"]["encoded_rgb_values_byte_identical"] is False
    assert receipt["checks"]["ffprobe"]["stream"]["nb_read_frames"] == "2"
    assert calls[0][calls[0].index("-vf") + 1] == (
        "scale=in_range=full:out_range=tv:out_color_matrix=bt709"
    )
    assert calls[0][-1].endswith(".mp4")
    assert not list(tmp_path.glob(".result.*.mp4"))


@pytest.mark.parametrize(
    "mutation, message",
    [
        ("changed", "changed"),
        ("count", "count"),
        ("path", "contiguous"),
        ("extra", "exactly"),
    ],
)
def test_invalid_sequence_is_rejected_before_tools(
    tmp_path, monkeypatch, mutation, message
):
    root = capture(tmp_path)
    manifest_path = root / "capture.json"
    manifest = json.loads(manifest_path.read_text())
    if mutation == "changed":
        (root / "frames/000000.png").write_bytes(b"changed")
    elif mutation == "count":
        manifest["frame_count"] = 3
        manifest_path.write_text(json.dumps(manifest))
    elif mutation == "path":
        manifest["frames"][0]["path"] = "../outside.png"
        manifest_path.write_text(json.dumps(manifest))
    else:
        (root / "frames/000002.png").write_bytes(b"extra")
    monkeypatch.setattr(
        export.shutil, "which", lambda name: pytest.fail("tool lookup ran")
    )
    with pytest.raises(ValueError, match=message):
        export.export_video(root, tmp_path / "result.mp4")


def test_odd_dimensions_and_existing_outputs_are_rejected(tmp_path, monkeypatch):
    root = capture(tmp_path, width=3)
    with pytest.raises(ValueError, match="even"):
        export.export_video(root, tmp_path / "result.mp4")
    root = capture(tmp_path / "second", width=4)
    output = tmp_path / "exists.mp4"
    output.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        export.export_video(root, output)
    assert output.read_bytes() == b"preserve"


def test_missing_tool_is_reported_without_output(tmp_path, monkeypatch):
    root = capture(tmp_path)
    monkeypatch.setattr(
        export.shutil,
        "which",
        lambda name: None if name == "ffmpeg" else "/tools/ffprobe",
    )
    with pytest.raises(FileNotFoundError, match="both ffmpeg and ffprobe"):
        export.export_video(root, tmp_path / "result.mp4")
    assert not (tmp_path / "result.mp4").exists()


def test_ffprobe_mismatch_cleans_temporary_and_publishes_nothing(tmp_path, monkeypatch):
    root = capture(tmp_path)
    fake_tools(monkeypatch, stream=probe_stream(count=1))
    output = tmp_path / "result.mp4"
    with pytest.raises(RuntimeError, match="nb_read_frames"):
        export.export_video(root, output)
    assert not output.exists()
    assert not output.with_suffix(".mp4.json").exists()
    assert not list(tmp_path.glob(".result.*.mp4"))


def test_export_never_promotes_preview_capture(tmp_path, monkeypatch):
    root = capture(tmp_path, status="preview")
    fake_tools(monkeypatch)
    export.export_video(root, tmp_path / "result.mp4")
    assert json.loads((tmp_path / "result.mp4.json").read_text())["status"] == "preview"


def test_changed_plan_is_rejected_before_encoding(tmp_path, monkeypatch):
    root = capture(tmp_path)
    manifest_path = root / "capture.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["plan_sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(export.shutil, "which", lambda _: pytest.fail("encoder ran"))
    with pytest.raises(ValueError, match="plan"):
        export.export_video(root, tmp_path / "result.mp4")


def test_nonfinite_encoded_duration_is_rejected(tmp_path, monkeypatch):
    root = capture(tmp_path)
    fake_tools(monkeypatch, stream=probe_stream(duration="nan"))
    with pytest.raises(RuntimeError, match="duration"):
        export.export_video(root, tmp_path / "result.mp4")
