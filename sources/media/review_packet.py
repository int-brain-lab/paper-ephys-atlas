"""Revalidate two full review exports and build stills; never accept manual motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .controller import DemoController, DemoState
from .data import load_bundle, sha256
from .export import _capture, _probe
from .recording import apply_frame
from .renderer import validate_layouts
from .timeline import VideoTimeline

INDICES = {
    "features": (0, 179, 180, 359, 360, 539),
    "sweep": (0, 1, 269, 270, 271, 538, 539),
}


def validate_plan(plan, data, bundle, mode):
    """Recompute every scientific state independently of captured controller state."""
    if (
        plan["mode"],
        plan["frame_count"],
        plan["fps"],
        plan["width"],
        plan["height"],
    ) != (
        mode,
        540,
        30,
        1280,
        720,
    ):
        raise ValueError("review packet requires the full default shot profile")
    if plan["bundle_manifest_sha256"] != sha256(bundle):
        raise ValueError("review bundle differs from recording plan")
    controller = DemoController(data, DemoState(**plan["initial_state"]))
    timeline = VideoTimeline(controller.state, controller.ap_bounds_um)
    expected = [apply_frame(controller, timeline, i) for i in range(540)]
    if plan["frames"] != expected:
        raise ValueError(
            "recorded scientific frame states differ from recomputed timeline"
        )
    if mode == "features" and any(f["ap_um"] != -1200 for f in expected):
        raise ValueError("feature plane differs from specified -1200 um")
    return expected


def contact_sheet(paths, indices, destination):
    from PIL import Image, ImageDraw

    width, height, label_height = 426, 240, 28
    sheet = Image.new(
        "RGB", (width * 3, (height + label_height) * ((len(indices) + 2) // 3)), "white"
    )
    draw = ImageDraw.Draw(sheet)
    for cell, index in enumerate(indices):
        with Image.open(paths[index]) as original:
            thumb = original.convert("RGB").resize(
                (width, height), Image.Resampling.LANCZOS
            )
        x, y = (cell % 3) * width, (cell // 3) * (height + label_height)
        sheet.paste(thumb, (x, y))
        draw.text(
            (x + 8, y + height + 6),
            f"Frame {index} | t={index / 30:.3f}s",
            fill="black",
        )
    sheet.save(destination)


def make_packet(bundle, features, sweep, output):
    output = Path(output)
    if output.exists():
        raise FileExistsError("packet destination must be new")
    data = load_bundle(bundle)
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        raise FileNotFoundError("ffprobe is required")
    # Validate all inputs before creating any apparently successful packet.
    validated = {}
    for mode, directory in (("features", features), ("sweep", sweep)):
        directory = Path(directory)
        manifest, capture_hash, paths = _capture(directory)
        plan = json.loads((directory / "plan.json").read_text())
        frames = validate_plan(plan, data, bundle, mode)
        layouts = [f.get("layout") for f in manifest["frames"]]
        if any(layout is not None for layout in layouts):
            if any(layout is None for layout in layouts):
                raise ValueError("incomplete native layout evidence")
            validate_layouts(layouts)
            if mode == "sweep" and any(
                layout["view_matrix"] != layouts[0]["view_matrix"] for layout in layouts
            ):
                raise ValueError("sweep native camera moved")
        video = directory.with_suffix(".mp4")
        receipt_path = video.with_suffix(".mp4.json")
        receipt = json.loads(receipt_path.read_text())
        if (
            receipt["output_sha256"] != sha256(video)
            or receipt["capture_manifest_sha256"] != capture_hash
        ):
            raise ValueError("video or export provenance has changed")
        metadata = _probe(ffprobe, video, manifest)
        validated[mode] = (directory, video, manifest, paths, frames, metadata)
    output.mkdir(parents=True)
    records = {}
    for mode, (
        directory,
        video,
        manifest,
        paths,
        frames,
        metadata,
    ) in validated.items():
        contact_sheet(paths, INDICES[mode], output / f"{mode}-contact-sheet.png")
        selections = {"overlap": 270 if mode == "sweep" else 0}
        if mode == "features":
            # AP plane is normal to Y: smallest absolute camera Y is edge-on.
            selections["edge"] = int(
                np.argmin([abs(f["camera_eye"][1]) for f in frames])
            )
        for name, index in selections.items():
            shutil.copyfile(paths[index], output / f"{mode}-{name}-{index:06d}.png")
        records[mode] = {
            "video": str(video),
            "video_sha256": sha256(video),
            "capture": str(directory),
            "frame_count": len(paths),
            "capture_sha256": sha256(directory / "capture.json"),
            "plan_sha256": sha256(directory / "plan.json"),
            "scientific_states": "all 540 recomputed and matched",
            "pngs": "all 540 hashes, ordering, shape and PNG integrity verified",
            "metadata": metadata,
            "status": manifest["status"],
            "components": manifest["components"],
            "native_unique_frames": len(
                {f["native_rgba_sha256"] for f in manifest["frames"]}
            ),
            "ap_endpoints_um": [frames[0]["ap_um"], frames[-1]["ap_um"]],
            "feature_counts": {
                feature: sum(f["feature"] == feature for f in frames)
                for feature in {f["feature"] for f in frames}
            },
            "still_indices": selections,
            "native_layout": "all frames: identical plot rectangles, model/projection matrices and gutter"
            if manifest["frames"][0].get("layout")
            else "not recorded by historical capture",
        }
    result = {
        "status": "passed-technical-export-checks",
        "videos": records,
        "stills": {p.name: sha256(p) for p in output.glob("*.png")},
        "manual_motion_acceptance": "pending-user-review",
        "scientific_editorial_acceptance": "pending-user-review",
        "native_profile_acceptance": "consult separate native-probe results; not implied by export checks",
    }
    (output / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    (output / "MANUAL_REVIEW.md").write_text(
        "# User review — not automated acceptance\n\n"
        "- Play both encoded MP4s at normal speed: camera, framing/crop, opacity, overlap and label legibility.\n"
        "- Features: check 6s/12s cuts, all three colorbars, orbit speed and loop boundary.\n"
        "- Sweep: fixed camera, endpoint empty slices, snapped AP motion, linked panels and proximity fading.\n"
        "- Review separate native results: strict draw-order evidence may remain failed despite valid exports.\n"
        "- Approve captions: pooled bilateral regional means, learned LF RMS prediction, proximity not uncertainty.\n"
        "- Confirm signed amplitude values, V source/µV labels, RMS dB reference and fixed ranges/LUT.\n"
        "- Select and freeze the final immutable scientific snapshot; W39 remains a development selection.\n"
        "- Decide final editorial/codec settings before separately authorizing publication.\n"
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "features", "sweep", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    result = make_packet(args.bundle, args.features, args.sweep, args.output)
    print(result["status"])


if __name__ == "__main__":
    main()
