"""Retention preserves the verified latest run and rendering dependencies."""

import json

import pytest

from media.cleanup import cleanup
from media.data import sha256


def delivery(root):
    keep = root / "new"
    site = keep / "site"
    site.mkdir(parents=True)
    files = {}
    for name in ("features.mp4", "sweep.mp4"):
        path = site / name
        path.write_bytes(b"video")
        files[name] = sha256(path)
    (site / "delivery.json").write_text(json.dumps({"files": files}))
    return keep


def test_cleanup_preserves_inputs_runtime_reports_and_latest(tmp_path):
    keep = delivery(tmp_path)
    capture = tmp_path / "old" / "videos" / "features"
    (capture / "frames").mkdir(parents=True)
    (capture / "plan.json").write_text("{}")
    video = capture.with_suffix(".mp4")
    video.write_bytes(b"old")
    report = tmp_path / "old" / "audit.json"
    report.write_text("{}")
    runtime = tmp_path / "old" / "ibl-datoviz-runtime"
    runtime.mkdir()
    protected = runtime / "example.mp4"
    protected.write_bytes(b"runtime fixture")
    outside = tmp_path.parent / (tmp_path.name + "-outside.mp4")
    outside.write_bytes(b"external")
    (tmp_path / "external.mp4").symlink_to(outside)
    assert set(cleanup(keep, root=tmp_path)) == {capture, video}
    assert video.exists()
    cleanup(keep, root=tmp_path, apply=True)
    assert not video.exists() and not capture.exists()
    assert report.exists() and protected.exists() and outside.exists()
    assert (tmp_path / "latest").resolve() == keep
    assert cleanup(keep, root=tmp_path) == []


def test_corrupt_latest_prevents_deletion(tmp_path):
    keep = delivery(tmp_path)
    old = tmp_path / "old.mp4"
    old.write_bytes(b"old")
    (keep / "site" / "features.mp4").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="hash mismatch"):
        cleanup(keep, root=tmp_path, apply=True)
    assert old.exists()


def test_keep_must_be_direct_child(tmp_path):
    with pytest.raises(ValueError, match="run directory"):
        cleanup(tmp_path, root=tmp_path, apply=True)


def test_existing_flat_latest_videos_become_verified_delivery_pointer(tmp_path):
    keep = delivery(tmp_path)
    latest = tmp_path / "latest"
    latest.mkdir()
    for name in ("features.mp4", "sweep.mp4"):
        (latest / name).write_bytes(b"previous delivery")
    assert len(cleanup(keep, root=tmp_path)) == 2
    assert not latest.is_symlink()
    cleanup(keep, root=tmp_path, apply=True)
    assert latest.is_symlink() and latest.resolve() == keep
    assert (latest / "site" / "sweep.mp4").read_bytes() == b"video"


def test_unrelated_latest_files_abort_before_deleting_any_videos(tmp_path):
    keep = delivery(tmp_path)
    old = tmp_path / "old.mp4"
    old.write_bytes(b"old")
    latest = tmp_path / "latest"
    latest.mkdir()
    (latest / "notes.txt").write_text("unrelated data")
    with pytest.raises(ValueError, match="unrelated"):
        cleanup(keep, root=tmp_path, apply=True)
    assert old.exists()
    assert (latest / "notes.txt").read_text() == "unrelated data"
