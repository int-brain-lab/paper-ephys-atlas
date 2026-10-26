"""Build a self-contained file:// PNG evidence viewer, never a published website."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageDraw

from .data import sha256
from .recording import array_hash
from .transparency_analysis import compare, unique_comparisons


def aggregate(records):
    """Pixel-weighted totals, retaining per-case outliers in adjacent tables."""
    result = {}
    for group in sorted({r["group"] for r in records}):
        rows = [r for r in records if r["group"] == group]
        result[group] = {
            "pairs": len(rows),
            "strict_failures": sum(
                not r["metrics"]["strict_rgba8_delta_le1"] for r in rows
            ),
        }
        for region in ("full", "scene_roi"):
            stats = [r["metrics"][region] for r in rows]
            total = sum(s["pixels"] for s in stats)
            counts = {
                str(t): sum(s["rgb_counts_gt"][str(t)] for s in stats)
                for t in (0, 1, 2, 4)
            }
            result[group][region] = {
                "pixels": total,
                "max_rgb": max(s["rgb_max"] for s in stats),
                "counts_gt": counts,
                "fractions_gt": {k: v / total for k, v in counts.items()},
                "alpha_changed": sum(s["alpha_changed"] for s in stats),
                "absolute_channel_sum_rgba": np.sum(
                    [s["absolute_channel_sum_rgba"] for s in stats], axis=0
                ).tolist(),
            }
    return result


def footprint(image, roi):
    """Observed single-layer nonwhite pixel footprint, not a fragment count."""
    result = np.zeros(image.shape[:2], bool)
    x0, y0, x1, y1 = roi
    result[y0:y1, x0:x1] = np.any(image[y0:y1, x0:x1, :3] != 255, axis=-1)
    return result


def boundary(mask, radius=2):
    padded = np.pad(mask, radius)
    h, w = mask.shape
    interior, exterior = mask.copy(), mask.copy()
    for y in range(2 * radius + 1):
        for x in range(2 * radius + 1):
            shifted = padded[y : y + h, x : x + w]
            interior &= shifted
            exterior |= shifted
    return exterior & ~interior


def location_evidence(records, roots):
    result = []
    for parent in sorted({r["parent"] for r in records if r["group"] == "ablation"}):
        masks = {}
        roi = None
        for name in ("mesh", "points", "plane"):
            r = next(
                r
                for r in records
                if r["group"] == "ablation"
                and r["parent"] == parent
                and r["layers"] == [name]
                and r["stride"] == 1
            )
            roi = r["metrics"]["roi_xyxy_exclusive"]
            masks[name] = footprint(
                np.array(Image.open(roots[r["id"]] / "images" / f"{r['id']}-A.png")),
                roi,
            )
        full = next(r for r in records if r["id"] == parent)
        images = [
            np.array(Image.open(roots[parent] / "images" / f"{parent}-{s}.png"))
            for s in ("A", "B")
        ]
        rgb = np.abs(images[0].astype(np.int16) - images[1].astype(np.int16))[
            ..., :3
        ].max(-1)
        categories = {
            **masks,
            "point_AND_plane": masks["points"] & masks["plane"],
            "point_AND_mesh": masks["points"] & masks["mesh"],
            "all_three": masks["points"] & masks["plane"] & masks["mesh"],
            "near_plane_boundary_2px": boundary(masks["plane"]),
            "near_mesh_silhouette_2px": boundary(masks["mesh"]),
            "outside_point_footprint": ~masks["points"],
        }
        counts = {
            name: {
                str(t): int(np.count_nonzero(mask & (rgb > t))) for t in (0, 1, 2, 4)
            }
            for name, mask in categories.items()
        }
        result.append(
            {
                "parent": parent,
                "definition": "Categories overlap. Nonwhite single-layer footprint, scene ROI only; ±2px morphological boundary. Not native fragment counts or an independent depth oracle.",
                "total_counts_gt": full["metrics"]["full"]["rgb_counts_gt"],
                "categories": counts,
            }
        )
    return result


def zero_hidden_evidence(records, roots):
    """Compare each zero-alpha control to the equivalent hidden-family case."""
    rows = []
    mapping = {
        "points-zero": "mesh+plane",
        "plane-zero": "mesh+points",
        "mesh-zero": "points+plane",
    }
    ids = {r["id"] for r in records}
    for record in records:
        control = record.get("control")
        if control not in mapping:
            continue
        parent = record["parent"]
        hidden = f"{parent}--{mapping[control]}--stride1"
        if hidden not in ids:
            raise ValueError("missing hidden-family counterpart")
        for order in ("A", "B"):
            a = np.array(
                Image.open(
                    roots[record["id"]] / "images" / f"{record['id']}-{order}.png"
                )
            )
            b = np.array(Image.open(roots[hidden] / "images" / f"{hidden}-{order}.png"))
            delta = np.abs(a.astype(np.int16) - b.astype(np.int16))
            rows.append(
                {
                    "parent": parent,
                    "control": control,
                    "hidden": hidden,
                    "order": order,
                    "max_rgba": int(delta.max()),
                    "changed_pixels": int(np.count_nonzero(np.any(delta, axis=-1))),
                }
            )
    return {"all_exact": all(r["max_rgba"] == 0 for r in rows), "comparisons": rows}


def write_csv(records, path):
    fields = [
        "id",
        "group",
        "parent",
        "max_rgb",
        "alpha_max",
        "alpha_changed",
        "gt0",
        "gt1",
        "gt2",
        "gt4",
        "full_pixels",
        "roi_pixels",
        "roi_gt1_fraction",
        "mean_changed",
        "mean_roi",
        "strict_gate",
        "bbox",
        "centroid",
    ]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for r in records:
            m = r["metrics"]
            f = m["full"]
            roi = m["scene_roi"]
            writer.writerow(
                {
                    "id": r["id"],
                    "group": r["group"],
                    "parent": r.get("parent", ""),
                    "max_rgb": f["rgb_max"],
                    "alpha_max": f["alpha_max"],
                    "alpha_changed": f["alpha_changed"],
                    **{f"gt{t}": f["rgb_counts_gt"][str(t)] for t in (0, 1, 2, 4)},
                    "full_pixels": f["pixels"],
                    "roi_pixels": roi["pixels"],
                    "roi_gt1_fraction": roi["rgb_fractions_gt"]["1"],
                    "mean_changed": f["mean_max_rgb_changed"],
                    "mean_roi": roi["mean_max_rgb_whole"],
                    "strict_gate": m["strict_rgba8_delta_le1"],
                    "bbox": m["bbox_gt1_xyxy_exclusive"],
                    "centroid": m["centroid_gt1_xy"],
                }
            )


def compact_assets(records, output):
    """Share byte-identical PNGs; reserve optional overlays for ordinary cases.

    No source pixels, crops or maps are resampled or removed from comparisons.
    Diagnostic cases still have original A/B, heat/raw/amplified differences,
    exact crops, coordinates and static sheets; their overlay button uses A.
    """
    output = Path(output)
    for record in records:
        record["overlay_available"] = record["group"] not in ("ablation", "control")
        if not record["overlay_available"]:
            record["assets"]["locations"] = record["assets"]["A"]
    referenced = {p for r in records for p in r["assets"].values()}
    for path in (output / "assets").glob("*.png"):
        if path.relative_to(output).as_posix() not in referenced:
            path.unlink()
    hashes, replacements = {}, {}
    removed_bytes = 0
    for name in sorted(referenced):
        path = output / name
        digest = sha256(path)
        if digest in hashes:
            replacements[name] = hashes[digest]
            removed_bytes += path.stat().st_size
            path.unlink()
        else:
            hashes[digest] = name
    for record in records:
        record["assets"] = {
            key: replacements.get(name, name) for key, name in record["assets"].items()
        }
    return {
        "byte_identical_pngs_shared": len(replacements),
        "deduplicated_bytes": removed_bytes,
        "note": "Optional boxes only for ordinary cases. All exact raw A/B pairs and crops retained via relative shared assets.",
    }


def build(reports, output, old=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    assets = output / "assets"
    assets.mkdir()
    records, roots, receipts = [], {}, []
    for path in reports:
        path = Path(path)
        report = json.loads(path.read_text())
        receipts.append(report["context"])
        for record in report["records"]:
            if record["id"] in roots:
                raise ValueError("duplicate case ID across capture reports")
            records.append(record)
            roots[record["id"]] = path.parent
    if old:
        old = Path(old)
        report = json.loads(old.read_text())
        historical_hashes = {
            case["case_id"]: case["native_rgba_sha256"] for case in report["cases"]
        }
        for case in report["cases"]:
            if case["draw_order"] != "plane-points":
                continue
            name = case["case_id"].removesuffix("-plane-points")
            images = [
                np.array(Image.open(old.parent / f"{name}-{s}.png"))
                for s in ("points-plane", "plane-points")
            ]
            m = compare(*images)
            record = {
                "id": "old640-" + name,
                "group": "earlier-640",
                "state": case["state"],
                "metrics": m,
                "rgba_hashes": [
                    historical_hashes[f"{name}-{s}"]
                    for s in ("points-plane", "plane-points")
                ],
                "old_image_names": [
                    f"{name}-{s}.png" for s in ("points-plane", "plane-points")
                ],
                "roi_note": "Historical scene ROI not recorded: ROI metrics use full frame; full-frame comparison only, not paired 1440p scaling equivalence.",
            }
            records.append(record)
            roots[record["id"]] = old.parent
    zero_hidden = zero_hidden_evidence(records, roots)
    (output / "zero-hidden.json").write_text(json.dumps(zero_hidden, indent=2) + "\n")
    locations = location_evidence(records, roots)
    (output / "locations.json").write_text(json.dumps(locations, indent=2) + "\n")
    write_csv(records, output / "metrics.csv")
    summary = aggregate(records)
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    # Rank both maximum severity and area; leave every case accessible.
    records.sort(
        key=lambda r: (
            -r["metrics"]["full"]["rgb_max"],
            -r["metrics"]["full"]["rgb_counts_gt"]["1"],
            r["id"],
        )
    )
    for r in records:
        name = r["id"]
        root = roots[name]
        images = []
        r["assets"] = {}
        for i, s in enumerate(("A", "B")):
            source = (
                root / r["old_image_names"][i]
                if "old_image_names" in r
                else root / "images" / f"{name}-{s}.png"
            )
            dest = assets / f"{name}-{s}.png"
            shutil.copyfile(source, dest)
            r["assets"][s] = dest.relative_to(output).as_posix()
            images.append(Image.open(dest).convert("RGBA"))
        exact = [np.asarray(im) for im in images]
        recomputed = compare(*exact, r["metrics"]["roi_xyxy_exclusive"])
        for key in ("rgb_max", "rgb_counts_gt", "alpha_max", "alpha_changed"):
            if recomputed["full"][key] != r["metrics"]["full"][key]:
                raise ValueError("capture metrics no longer match exact images")
        r["metrics"] = recomputed
        r["points_uploaded"] = r.get("input_invariants", [{}])[0].get(
            "diagnostic_point_count", 399164
        )
        r["points_layer_enabled"] = "points" in r.get("layers", ["points"])
        r["diagnostic_note"] = (
            "Original values/positions; every stride-th row on owned copy"
            if r.get("stride", 1) != 1
            else "Full scientific population unless a layer is hidden or explicit alpha/record-order control is named"
        )
        a, b = [im.astype(np.int16) for im in exact]
        delta = np.abs(a - b)
        rgb = delta[..., :3].max(-1)
        maximum = int(rgb.max())
        h, w = rgb.shape
        heat = np.zeros((h, w, 3), np.uint8)
        heat[..., 0] = np.rint(rgb * 255 / max(1, maximum)).astype(np.uint8)
        heat[..., 1] = np.where(rgb > 1, 60, 0).astype(np.uint8)
        heat[..., 2] = np.where(rgb > 0, 40, 0).astype(np.uint8)
        amplified = np.minimum(delta[..., :3] * 32, 255).astype(np.uint8)
        overlay = images[0].convert("RGB")
        draw = ImageDraw.Draw(overlay)
        for item in r["metrics"]["components_gt1"][:30]:
            box = item["bbox_xyxy_exclusive"]
            draw.rectangle(
                [box[0] - 3, box[1] - 3, box[2] + 2, box[3] + 2],
                outline=(255, 0, 180),
                width=2,
            )
        for key, im in (
            ("heat", Image.fromarray(heat)),
            ("rawdelta", Image.fromarray(delta[..., :3].astype(np.uint8))),
            ("amplified", Image.fromarray(amplified)),
            ("locations", overlay),
        ):
            dest = assets / f"{name}-{key}.png"
            im.save(dest)
            r["assets"][key] = dest.relative_to(output).as_posix()
        top = r["metrics"]["top_pixels"]
        x, y = (top[0]["x"], top[0]["y"]) if top else (w // 2, h // 2)
        cw, ch = min(160, w), min(160, h)
        x0, y0 = min(max(0, x - cw // 2), w - cw), min(max(0, y - ch // 2), h - ch)
        box = [x0, y0, x0 + cw, y0 + ch]
        r["crop_xyxy_exclusive"] = box
        sheet = Image.new("RGB", (cw * 4 * 3, ch * 4 + 96), "white")
        d = ImageDraw.Draw(sheet)
        d.text((8, 4), name, fill="black")
        for i, s in enumerate(("A", "B", "heat")):
            im = images[i] if i < 2 else Image.fromarray(heat)
            crop = im.crop(box)
            dest = assets / f"{name}-crop-{s}.png"
            crop.save(dest)
            r["assets"]["crop" + s] = dest.relative_to(output).as_posix()
            large = crop.resize((cw * 4, ch * 4), Image.Resampling.NEAREST)
            dest = assets / f"{name}-crop4x-{s}.png"
            large.save(dest)
            r["assets"]["crop4x" + s] = dest.relative_to(output).as_posix()
            sheet.paste(large.convert("RGB"), (i * cw * 4, 64))
            d.text(
                (i * cw * 4 + 8, 30),
                f"{s}: "
                + (
                    "UNAMPLIFIED, nearest 4x"
                    if i < 2
                    else f"HEAT ONLY 0..{maximum} RGB LSB"
                ),
                fill="black",
            )
        d.text(
            (8, ch * 4 + 70),
            f"Top-left origin. Crop {box}; exact 1:1 crops also supplied. Heat is diagnostic, not ordinary appearance.",
            fill="black",
        )
        dest = assets / f"{name}-sheet.png"
        sheet.save(dest)
        r["assets"]["sheet"] = dest.relative_to(output).as_posix()
    compact = compact_assets(records, output)
    portable = {
        "asset_compaction": compact,
        "records": records,
        "aggregate": summary,
        "duplicate_exact_pair_groups": unique_comparisons(
            [r for r in records if r["rgba_hashes"]]
        ),
        "locations": locations,
        "zero_hidden": zero_hidden,
        "limits": [
            "Not scientific acceptance or a depth oracle. No tolerance relaxation. No temporal flicker test. Diagnostic subsets are not production."
        ],
    }
    (output / "metrics.json").write_text(json.dumps(portable, indent=2) + "\n")
    # Deliberately omit filesystem-bound runtime contexts from the portable packet.
    runtime = [
        {
            "library_sha256": c["library_sha256"],
            "dependencies": {
                k: {"commit": v.get("commit"), "files": v["files"]}
                for k, v in c["dependencies"].items()
            },
            "bundle_sha256": c["bundle_sha256"],
            "points": c["points"],
            "dimensions": c["dimensions"],
            "fps": c["fps"],
            "media": c["media"],
        }
        for c in receipts
    ]
    (output / "runtime.json").write_text(json.dumps(runtime, indent=2) + "\n")
    (output / "index.html").write_text(
        HTML.replace("/*RECORDS*/", json.dumps(portable).replace("</", "<\\/"))
    )
    # Simple static ablation chart, alongside machine-readable tables.
    rows = [r for r in records if r["group"] in ("ablation", "control")]
    chart = Image.new("RGB", (1500, 70 + len(rows) * 24), "white")
    d = ImageDraw.Draw(chart)
    d.text(
        (10, 10),
        "Diagnostic ablations: RGB pixels >1 LSB. Full population stride1 is scientific baseline; subsets NOT production.",
        fill="black",
    )
    maxn = max((r["metrics"]["full"]["rgb_counts_gt"]["1"] for r in rows), default=1)
    for i, r in enumerate(sorted(rows, key=lambda r: r["id"])):
        y = 50 + i * 24
        n = r["metrics"]["full"]["rgb_counts_gt"]["1"]
        d.text((8, y), r["id"], fill="black")
        d.rectangle((900, y, 900 + int(480 * n / max(1, maxn)), y + 14), fill="#235ca0")
        d.text((1390, y), str(n), fill="black")
    chart.save(output / "ablations.png")
    write_csv(records, output / "metrics.csv")
    validate(output)
    return portable


def validate(output):
    """Check every generated relative link, image dimension/crop coordinate and hash."""
    output = Path(output)
    data = json.loads((output / "metrics.json").read_text())
    checked = 0
    for r in data["records"]:
        for name, path in r["assets"].items():
            p = Path(path)
            if p.is_absolute() or ".." in p.parts or not (output / p).is_file():
                raise ValueError(f"unsafe/missing asset {p}")
            with Image.open(output / p) as im:
                im.verify()
            checked += 1
        originals = [
            np.array(Image.open(output / r["assets"][key])) for key in ("A", "B")
        ]
        if originals[0].shape != originals[1].shape:
            raise ValueError("pair shape mismatch")
        h, w = originals[0].shape[:2]
        if (
            r.get("rgba_hashes")
            and [array_hash(im) for im in originals] != r["rgba_hashes"]
        ):
            raise ValueError("native RGBA hash mismatch")
        x0, y0, x1, y1 = r["crop_xyxy_exclusive"]
        if not 0 <= x0 < x1 <= w or not 0 <= y0 < y1 <= h:
            raise ValueError("crop outside full image")
        for key, im in zip(("cropA", "cropB"), originals):
            if not np.array_equal(
                np.array(Image.open(output / r["assets"][key])), im[y0:y1, x0:x1]
            ):
                raise ValueError("crop pixels do not match native original")
        for p in r["metrics"]["top_pixels"]:
            x, y = p["x"], p["y"]
            if not (0 <= x < w and 0 <= y < h):
                raise ValueError("top pixel outside full image")
            if (
                originals[0][y, x].tolist() != p["a_rgba"]
                or originals[1][y, x].tolist() != p["b_rgba"]
            ):
                raise ValueError("top pixel table differs from originals")
    html = (output / "index.html").read_text()
    for prohibited in (
        "https://",
        "http://",
        "fetch(",
        "XMLHttpRequest",
        "<canvas",
        "/home/",
    ):
        if prohibited in html:
            raise ValueError(f"viewer external dependency: {prohibited}")
    files = sorted(
        p
        for p in output.rglob("*")
        if p.is_file() and p.name not in ("SHA256SUMS", "validation.json")
    )
    (output / "SHA256SUMS").write_text(
        "".join(f"{sha256(p)}  {p.relative_to(output).as_posix()}\n" for p in files)
    )
    result = {
        "records": len(data["records"]),
        "image_links_checked": checked,
        "files_hashed": len(files),
        "offline_dependencies": 0,
        "crop_dimensions_valid": True,
        "all_native_rgba_hashes_and_exact_crop_pixels_valid": True,
        "top_pixel_coordinates_and_values_valid": True,
    }
    (output / "validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


HTML = r"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>WBOIT order evidence</title>
<style>body{font:15px system-ui;margin:20px;background:#eee;color:#111}button,select{font:inherit;margin:3px;padding:5px}h1{font-size:23px}pre{white-space:pre-wrap;font-size:12px}.controls{position:sticky;top:0;background:#eee;padding:8px;z-index:1}.scroll{overflow:auto;max-height:76vh;background:#aaa}#full{display:block;max-width:none;image-rendering:pixelated}.crops{display:flex;gap:15px;overflow:auto}.crops img{image-rendering:pixelated;display:block}.warning{background:#fff4bb;padding:8px}table{border-collapse:collapse}td,th{padding:4px;border:1px solid #bbb}a{color:#164b8e}</style>
<h1>WBOIT draw-order review — exact native pixels</h1><p class="warning">Strict gate remains separate from practical review. A = mesh → points → plane; B = plane → points → mesh. Diagnostic point-record controls also reverse point rows in B. No video/compression diffs; no temporal-flicker claim.</p>
<p><a href="REPORT.md">Decision report</a> · <a href="metrics.csv">All case CSV</a> · <a href="metrics.json">Full metrics/pixels</a> · <a href="locations.json">Location/footprint evidence</a> · <a href="zero-hidden.json">Zero vs hidden controls</a> · <a href="ablations.png">Static ablation chart</a> · <a href="runtime.json">Runtime hashes</a> · <a href="SOURCE_AUDIT.md">Source audit</a></p>
<div class="controls"><label>Rank <select id="rank"><option value="max">max delta</option><option value="area">pixels &gt;1</option></select></label><label>Group <select id="group"><option value="all">all</option></select></label><select id="case"></select><br>
<button id="toggle">Toggle A/B</button><button id="blink">Start blink (700ms)</button><select id="view"><option value="A">Original A (unamplified)</option><option value="B">Original B (unamplified)</option><option value="locations">A + boxes (largest 30 components &gt;1)</option><option value="heat">DIAGNOSTIC heatmap</option><option value="rawdelta">Raw absolute RGB delta (unamplified black image)</option><option value="amplified">DIAGNOSTIC abs RGB ×32 (clipped)</option></select><select id="scale"><option value="1">1:1 — one image pixel per CSS pixel</option><option value="0.35">Fit overview (scaled; not 1:1)</option><option value="2">Nearest 2×</option></select></div>
<p id="legend"></p><div class="scroll"><img id="full" alt="Exact original or labelled diagnostic"></div>
<h2>Unamplified crops (same coordinates)</h2><p id="cropnote"></p><select id="zoom"><option value="1">1:1 originals</option><option value="4">Nearest 4× originals</option></select><div class="crops"><div>A<img id="cropA" alt="A unamplified crop"></div><div>B<img id="cropB" alt="B unamplified crop"></div></div><p><a id="sheet">Open static Preview comparison sheet</a> · <a id="rawA">Exact full A</a> · <a id="rawB">Exact full B</a></p>
<h2 id="title"></h2><p id="counts"></p><table><thead><tr><th>x</th><th>y</th><th>A RGBA</th><th>B RGBA</th><th>absolute RGBA delta</th></tr></thead><tbody id="pixels"></tbody></table><details><summary>Scientific, native layout and numerical metadata</summary><pre id="meta"></pre></details>
<script>const D=/*RECORDS*/;const $=id=>document.getElementById(id);let rows=[],current=null,timer=null;
for(const g of [...new Set(D.records.map(r=>r.group))]){const o=new Option(g,g);$('group').add(o)}
function stop(){if(timer)clearInterval(timer);timer=null;$('blink').textContent='Start blink (700ms)'}
function list(){stop();rows=D.records.filter(r=>$('group').value==='all'||r.group===$('group').value);rows.sort((a,b)=>$('rank').value==='area'?b.metrics.full.rgb_counts_gt['1']-a.metrics.full.rgb_counts_gt['1']:b.metrics.full.rgb_max-a.metrics.full.rgb_max||b.metrics.full.rgb_counts_gt['1']-a.metrics.full.rgb_counts_gt['1']);$('case').replaceChildren(...rows.map((r,i)=>new Option(`${r.id} | max ${r.metrics.full.rgb_max} | >1 ${r.metrics.full.rgb_counts_gt['1']}`,i)));select()}
function select(){stop();current=rows[Number($('case').value)];const r=current,m=r.metrics,f=m.full,q=m.scene_roi;$('title').textContent=r.id;$('counts').textContent=`Strict gate: ${m.strict_rgba8_delta_le1?'PASS':'FAIL'}. RGB max ${f.rgb_max}/255; alpha max ${f.alpha_max}, alpha changed ${f.alpha_changed}. Counts >0/>1/>2/>4: ${[0,1,2,4].map(t=>f.rgb_counts_gt[t]).join(' / ')}. >1 full-frame ${(100*f.rgb_fractions_gt['1']).toFixed(6)}%; ${r.group==='earlier-640'?'full-frame fallback (historical ROI unavailable)':'scene ROI'} ${(100*q.rgb_fractions_gt['1']).toFixed(6)}%. Whole-ROI mean maxRGB ${q.mean_max_rgb_whole.toFixed(6)}; changed-only ${q.mean_max_rgb_changed.toFixed(4)}. Outside ROI RGB max ${m.outside_roi.rgb_max}.`;$('meta').textContent=JSON.stringify(r,null,2);$('pixels').replaceChildren(...m.top_pixels.map(p=>{const tr=document.createElement('tr');for(const v of [p.x,p.y,p.a_rgba,p.b_rgba,p.abs_rgba]){const td=document.createElement('td');td.textContent=Array.isArray(v)?v.join(', '):v;tr.append(td)}return tr}));$('cropnote').textContent=`Top-left coordinate origin, exclusive end. Crop [x0,y0,x1,y1] = ${r.crop_xyxy_exclusive.join(', ')}. CSS 1:1 is not guaranteed a physical Retina display pixel; use nearest 4× or Preview actual size.`;for(const [id,key]of [['sheet','sheet'],['rawA','A'],['rawB','B']])$(id).href=r.assets[key];show();crops()}
function show(){if(!current)return;const v=$('view').value;$('full').src=current.assets[v];$('full').style.width=(current.id.startsWith('old640-')?640:2560)*Number($('scale').value)+'px';const max=current.metrics.full.rgb_max;$('legend').textContent=v==='heat'?`DIAGNOSTIC ONLY: black=0; red intensity 0..255 maps linearly to max abs RGB 0..${max} LSB, green marks >1; blue marks any change. Per-case normalization; not ordinary appearance.`:v==='rawdelta'?'RAW DELTA: exact per-channel absolute RGB bytes, no amplification; alpha delta is separately quantified. Black/dark image is not original appearance.':v==='amplified'?'DIAGNOSTIC ONLY: per-channel absolute RGB delta ×32, clipped at255 on black. Not ordinary appearance.':v==='locations'?(current.overlay_available?'Original A with magenta boxes around the 30 largest >1 components; boxes are annotations, not artifacts.':'Original A: no optional boxes for diagnostic cases; use heatmap and top-pixel coordinates instead.'):'UNAMPLIFIED native original. Scroll for 1:1; toggle A/B or inspect identical-coordinate crops.'}
function crops(){for(const s of ['A','B'])$('crop'+s).src=current.assets[($('zoom').value==='4'?'crop4x':'crop')+s]}
$('rank').onchange=list;$('group').onchange=list;$('case').onchange=select;$('view').onchange=()=>{stop();show()};$('scale').onchange=show;$('zoom').onchange=crops;$('toggle').onclick=()=>{$('view').value=$('view').value==='A'?'B':'A';show()};$('blink').onclick=()=>{if(timer){stop();return}$('view').value='A';show();timer=setInterval(()=>{$('view').value=$('view').value==='A'?'B':'A';show()},700);$('blink').textContent='Stop blink'};$('group').value='actual-video';if(!$('group').value)$('group').value='all';list();</script></html>"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reports", nargs="+", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--old", type=Path)
    a = p.parse_args()
    build(a.reports, a.output, a.old)


if __name__ == "__main__":
    main()
