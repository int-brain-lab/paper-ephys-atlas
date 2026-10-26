"""Bounded native order evidence. Never modifies the renderer or scientific bundle."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image

from .acceptance import make_cases
from .controller import DemoController, DemoState
from .data import load_bundle, sha256
from .native_acceptance import _capture, _open, pixel_difference
from .recording import array_hash, code_receipt, describe_frame
from .renderer import MediaRenderer
from .timeline import VideoTimeline
from .transparency_analysis import compare, unique_comparisons


def roi_for(layout):
    """Snap float32 viewport roundoff, then cover actual plot pixel extent."""
    r = layout["plots"]["scene"]

    def snap(v):
        return round(v) if abs(v - round(v)) < 1e-3 else v

    return [
        math.floor(snap(r["x"])),
        math.floor(snap(r["y"])),
        math.ceil(snap(r["x"] + r["width"])),
        math.ceil(snap(r["y"] + r["height"])),
    ]


def select_ablations(records, case_ids=None):
    """Select bounded extremes, or explicitly requested captured cases."""
    if case_ids:
        selected = [r for r in records if r["id"] in case_ids]
        if {r["id"] for r in selected} != set(case_ids):
            raise ValueError("unknown ablation case id")
        return selected
    grid = [r for r in records if r["group"] == "scientific-grid"]
    video = [r for r in records if r["group"] == "actual-video"]
    selected = [
        max(grid, key=lambda r: r["metrics"]["full"]["rgb_max"]),
        max(grid, key=lambda r: r["metrics"]["full"]["rgb_counts_gt"]["1"]),
        max(video, key=lambda r: r["metrics"]["full"]["rgb_counts_gt"]["1"]),
    ]
    return list({r["id"]: r for r in selected}.values())


def run(bundle, output, video_root, *, ablate=None, case_ids=None):
    """All 36 case pairs + exact short-plan states; optional focused ablations."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    data = load_bundle(bundle)
    immutable = {
        name: array_hash(value)
        for name, value in vars(data).items()
        if isinstance(value, np.ndarray)
    }
    immutable["values"] = {k: array_hash(v) for k, v in data.values.items()}
    context = {
        "bundle_sha256": sha256(bundle),
        "points": len(data.positions_um),
        "library_sha256": sha256(os.environ["DATOVIZ_LIBRARY"]),
        "dependencies": {
            name: code_receipt(Path(importlib.import_module(name).__file__).parent)
            for name in ("datoviz", "ibl_datoviz", "ibl_anatomy")
        },
        "media": code_receipt(Path(__file__).parent),
        "scientific_arrays": immutable,
        "dimensions": [2560, 1440],
        "fps": 30,
        "orders": ["mesh,points,plane", "plane,points,mesh"],
        "capture": "native unannotated RGBA8; synchronous render_once/readback, no GUI/callbacks",
    }
    records = []
    jobs = []
    if ablate is None:
        for case in make_cases(data)["cases"][::2]:
            jobs.append(
                {
                    "id": case["case_id"].removesuffix("-points-plane"),
                    "state": case["state"],
                    "group": "scientific-grid",
                    "scientific_case": case,
                }
            )
        for mode, indices in (
            ("features", (0, 119, 120, 239, 240, 320, 359)),
            ("sweep", (0, 1, 149, 150, 298, 299)),
        ):
            root = Path(video_root) / mode
            plan = json.loads((root / "plan.json").read_text())
            capture = json.loads((root / "capture.json").read_text())
            if (plan["width"], plan["height"], plan["fps"]) != (2560, 1440, 30):
                raise ValueError("requires actual 1440p short plans")
            timeline = VideoTimeline(
                DemoState(**plan["initial_state"]),
                tuple(plan["ap_bounds_um"]),
                fps=plan["fps"],
                frame_count=plan["frame_count"],
            )
            for index in indices:
                state = asdict(timeline.state_at_frame(index))
                controller = DemoController(data, DemoState(**state))
                observed = describe_frame(controller, timeline, index)
                if observed != plan["frames"][index]:
                    raise ValueError("actual plan scientific state mismatch")
                jobs.append(
                    {
                        "id": f"video-{mode}-{index:06d}",
                        "state": state,
                        "group": "actual-video",
                        "video": {
                            "index": index,
                            "frame_count": timeline.frame_count,
                            "plan_sha256": sha256(root / "plan.json"),
                            "observed": observed,
                            "original_native_hash": capture["frames"][index][
                                "native_rgba_sha256"
                            ],
                            "layout": capture["frames"][index]["layout"],
                        },
                    }
                )
    else:
        previous = json.loads(Path(ablate).read_text())
        selected = select_ablations(previous["records"], case_ids)
        for r in selected:
            for layers in (
                "mesh",
                "points",
                "plane",
                "mesh+points",
                "mesh+plane",
                "points+plane",
                "mesh+points+plane",
            ):
                for stride in (1, 4, 16) if "points" in layers else (1,):
                    jobs.append(
                        {
                            "id": f"{r['id']}--{layers}--stride{stride}",
                            "state": r["state"],
                            "group": "ablation",
                            "parent": r["id"],
                            "layers": layers.split("+"),
                            "stride": stride,
                        }
                    )
            for control in (
                "points-zero",
                "plane-zero",
                "mesh-zero",
                "low-alpha",
                "reverse-point-records",
                "points-only-reverse-records",
            ):
                jobs.append(
                    {
                        "id": f"{r['id']}--{control}",
                        "state": r["state"],
                        "group": "control",
                        "parent": r["id"],
                        "control": control,
                    }
                )
    for job in jobs:
        pair, layouts, invariants, repeats = [], [], [], []
        for reverse in (False, True):
            controller = DemoController(data, DemoState(**job["state"]))
            renderer = MediaRenderer(
                controller,
                2560,
                1440,
                render_profile="shared-wboit",
                reverse_order=reverse,
            )
            try:
                _open(renderer)
                frame = controller.frame()
                invariant = {
                    name: array_hash(getattr(frame, name))
                    for name in ("channel_colors", "slice_rgba", "plane_corners_um")
                }
                invariant["positions"] = array_hash(data.positions_um)
                invariant["normalized_mesh"] = array_hash(renderer.brain_positions)
                control = job.get("control")
                stride = job.get("stride", 1)
                # Diagnostic copies preserve original rows and associated attributes.
                if stride != 1 or control in (
                    "points-zero",
                    "low-alpha",
                    "reverse-point-records",
                    "points-only-reverse-records",
                ):
                    from ibl_datoviz import PointCollection

                    indices = np.arange(len(data.positions_um))[::stride]
                    if reverse and control in (
                        "reverse-point-records",
                        "points-only-reverse-records",
                    ):
                        indices = indices[::-1]
                    colors = np.array(frame.channel_colors[indices], copy=True)
                    if control == "points-zero":
                        colors[:, 3] = 0
                    if control == "low-alpha":
                        colors[:, 3] = np.rint(colors[:, 3] * 0.25).astype(np.uint8)
                    points = PointCollection.from_arrays(
                        data.positions_um[indices],
                        colors,
                        sizes_px=renderer.point_layer.data.sizes_px[indices],
                    )
                    renderer.point_layer.replace(points)
                    invariant["diagnostic_point_count"] = len(indices)
                    invariant["diagnostic_index_hash"] = array_hash(indices)
                if control == "plane-zero" or control == "low-alpha":
                    pixels = np.array(renderer.plane_layer.data.rgba, copy=True)
                    pixels[..., 3] = (
                        0
                        if control == "plane-zero"
                        else np.rint(pixels[..., 3] * 0.25).astype(np.uint8)
                    )
                    renderer.plane_layer.update_pixels(pixels)
                if control == "mesh-zero" or control == "low-alpha":
                    colors = np.array(
                        renderer._arrays[(id(renderer.brain), "color")], copy=True
                    )
                    colors[:, 3] = (
                        0
                        if control == "mesh-zero"
                        else np.rint(colors[:, 3] * 0.25).astype(np.uint8)
                    )
                    renderer._data(renderer.brain, "color", colors)
                layers = job.get(
                    "layers",
                    ["points"]
                    if control == "points-only-reverse-records"
                    else ["mesh", "points", "plane"],
                )
                for name, visual in (
                    ("mesh", renderer.brain),
                    ("points", renderer.point_layer.visual),
                    ("plane", renderer.plane_layer.visual),
                ):
                    renderer._check(
                        renderer.dvz.dvz_visual_set_visible(visual, name in layers),
                        f"{name} visibility",
                    )
                first, repeated = _capture(renderer), _capture(renderer)
                repeat = pixel_difference(first, repeated)
                if repeat["changed_pixels"]:
                    raise RuntimeError(f"unsettled capture {job['id']}")
                layout = renderer.layout_receipt()
                if "video" in job and layout != job["video"]["layout"]:
                    raise RuntimeError("video native layout mismatch")
                if (
                    "video" in job
                    and not reverse
                    and array_hash(first) != job["video"]["original_native_hash"]
                ):
                    raise RuntimeError("original video native pixels mismatch")
                suffix = "B" if reverse else "A"
                Image.fromarray(first).save(
                    output / "images" / f"{job['id']}-{suffix}.png"
                )
                pair.append(first)
                layouts.append(layout)
                repeats.append(repeat)
                invariants.append(invariant)
            finally:
                renderer._release_resources()
        if layouts[0] != layouts[1]:
            raise RuntimeError("order changed native geometry")
        if (
            invariants[0] != invariants[1]
            and "reverse-records" not in job.get("control", "")
            and job.get("control") != "reverse-point-records"
        ):
            raise RuntimeError("order changed scientific inputs")
        record = {
            **job,
            "rgba_hashes": [array_hash(p) for p in pair],
            "layout": layouts[0],
            "input_invariants": invariants,
            "repeats": repeats,
            "metrics": compare(*pair, roi_for(layouts[0])),
        }
        records.append(record)
        (output / "records-partial.json").write_text(
            json.dumps(records, indent=2) + "\n"
        )
        (output / "progress.json").write_text(
            json.dumps(
                {"completed": len(records), "total": len(jobs), "last": job["id"]}
            )
            + "\n"
        )
        print(
            f"{len(records)}/{len(jobs)} {job['id']}: max {record['metrics']['full']['rgb_max']} gt1 {record['metrics']['full']['rgb_counts_gt']['1']}",
            flush=True,
        )
    for name, expected in immutable.items():
        actual = (
            {k: array_hash(v) for k, v in data.values.items()}
            if name == "values"
            else array_hash(getattr(data, name))
        )
        if actual != expected:
            raise RuntimeError("scientific bundle memory modified")
    if (
        sha256(bundle) != context["bundle_sha256"]
        or sha256(os.environ["DATOVIZ_LIBRARY"]) != context["library_sha256"]
    ):
        raise RuntimeError("bundle/library changed")
    for name, expected in context["dependencies"].items():
        if (
            code_receipt(Path(importlib.import_module(name).__file__).parent)["files"]
            != expected["files"]
        ):
            raise RuntimeError("dependency source changed")
    if code_receipt(Path(__file__).parent)["files"] != context["media"]["files"]:
        raise RuntimeError("media source changed during capture")
    report = {
        "context": context,
        "records": records,
        "duplicate_exact_pair_groups": unique_comparisons(records),
        "strict_gate_failures": [
            r["id"] for r in records if not r["metrics"]["strict_rgba8_delta_le1"]
        ],
        "all_repeats_exact": True,
        "input_geometry_invariance": True,
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video-root", required=True, type=Path)
    parser.add_argument("--ablate", type=Path)
    parser.add_argument(
        "--case-id",
        action="append",
        help="Captured case ID for focused additional ablation; requires --ablate",
    )
    args = parser.parse_args()
    if args.case_id and not args.ablate:
        parser.error("--case-id requires --ablate")
    run(
        args.bundle,
        args.output,
        args.video_root,
        ablate=args.ablate,
        case_ids=args.case_id,
    )


if __name__ == "__main__":
    main()
