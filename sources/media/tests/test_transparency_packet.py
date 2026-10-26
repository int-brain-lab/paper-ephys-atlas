import json

import numpy as np
from PIL import Image

from media.recording import array_hash
from media.transparency_analysis import compare
from media.transparency_packet import aggregate, boundary, build, footprint, validate


def test_packet_exact_assets_crops_and_offline_links(tmp_path):
    root = tmp_path / "capture"
    (root / "images").mkdir(parents=True)
    a = np.full((12, 14, 4), 255, np.uint8)
    b = a.copy()
    b[5, 8, :3] = [250, 252, 255]
    for s, im in [("A", a), ("B", b)]:
        Image.fromarray(im).save(root / "images" / f"case-{s}.png")
    record = {
        "id": "case",
        "group": "scientific-grid",
        "state": {},
        "rgba_hashes": [array_hash(a), array_hash(b)],
        "metrics": compare(a, b, [0, 1, 14, 12]),
    }
    context = {
        "library_sha256": "lib",
        "dependencies": {},
        "bundle_sha256": "bundle",
        "points": 399164,
        "dimensions": [14, 12],
        "fps": 30,
        "media": {},
    }
    path = root / "results.json"
    path.write_text(json.dumps({"context": context, "records": [record]}))
    out = tmp_path / "packet"
    report = build([path], out)
    assert len(report["records"]) == 1
    r = report["records"][0]
    assert np.array_equal(np.array(Image.open(out / r["assets"]["A"])), a)
    assert np.array_equal(np.array(Image.open(out / r["assets"]["cropB"])), b)
    assert validate(out)["image_links_checked"] == 13
    assert "fetch(" not in (out / "index.html").read_text()
    assert report["aggregate"]["scientific-grid"]["full"]["counts_gt"]["1"] == 1


def test_observed_footprints_and_boundaries():
    a = np.full((9, 9, 4), 255, np.uint8)
    a[2:7, 2:7, :3] = 0
    mask = footprint(a, [1, 1, 8, 8])
    assert mask.sum() == 25
    edge = boundary(mask, 1)
    assert edge[2, 2] and not edge[4, 4]
    assert not footprint(a, [0, 0, 1, 1]).any()


def test_aggregate_retains_worst_and_weighted_counts():
    a = np.zeros((2, 2, 4), np.uint8)
    b = a.copy()
    b[0, 0, 0] = 6
    records = [
        {"group": "g", "metrics": compare(a, b)},
        {"group": "g", "metrics": compare(a, a)},
    ]
    r = aggregate(records)["g"]
    assert r["strict_failures"] == 1
    assert r["full"]["max_rgb"] == 6
    assert r["full"]["fractions_gt"]["1"] == 1 / 8


def test_zero_hidden_controls_require_pixel_identity(tmp_path):
    from media.transparency_packet import zero_hidden_evidence

    root = tmp_path
    (root / "images").mkdir()
    records = [
        {"id": "p--points-zero", "parent": "p", "control": "points-zero"},
        {"id": "p--mesh+plane--stride1"},
    ]
    roots = {r["id"]: root for r in records}
    a = np.zeros((2, 2, 4), np.uint8)
    for r in records:
        for s in ("A", "B"):
            Image.fromarray(a).save(root / "images" / f"{r['id']}-{s}.png")
    assert zero_hidden_evidence(records, roots)["all_exact"]
    a[0, 0, 0] = 2
    Image.fromarray(a).save(root / "images" / "p--points-zero-B.png")
    report = zero_hidden_evidence(records, roots)
    assert not report["all_exact"]
    assert report["comparisons"][1]["max_rgba"] == 2


def test_compaction_shares_only_byte_identical_images(tmp_path):
    from media.transparency_packet import compact_assets

    a = np.zeros((2, 2, 4), np.uint8)
    (tmp_path / "assets").mkdir()
    for name in ("a", "b", "overlay"):
        Image.fromarray(a).save(tmp_path / "assets" / f"{name}.png")
    r = {
        "group": "ablation",
        "assets": {
            "A": "assets/a.png",
            "B": "assets/b.png",
            "locations": "assets/overlay.png",
        },
    }
    result = compact_assets([r], tmp_path)
    assert result["byte_identical_pngs_shared"] == 1
    assert r["assets"]["A"] == r["assets"]["B"] == r["assets"]["locations"]
    assert not r["overlay_available"]
    assert np.array_equal(np.array(Image.open(tmp_path / r["assets"]["A"])), a)


def test_duplicate_case_ids_are_not_silently_overwritten(tmp_path):
    import pytest

    report = tmp_path / "report.json"
    report.write_text(json.dumps({"context": {}, "records": [{"id": "same"}]}))
    with pytest.raises(ValueError, match="duplicate case ID"):
        build([report, report], tmp_path / "packet")
