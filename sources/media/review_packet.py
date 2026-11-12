"""Revalidate two full review exports and build stills; never accept manual motion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import numpy as np

from .controller import DemoController, DemoState
from .data import checked_path, load_bundle, sha256
from .export import _capture, _probe
from .recording import apply_frame, array_hash
from .renderer import colorbar_ramp, validate_layouts
from .timeline import VideoTimeline


def boundary_indices(mode, count):
    """Cuts bracketed on both sides, plus sweep endpoints and midpoint neighbors."""
    if mode == "features":
        if count < 3 or count % 3:
            raise ValueError("feature shot needs three equal holds")
        hold = count // 3
        return (0, hold - 1, hold, 2 * hold - 1, 2 * hold, count - 1)
    if mode != "sweep" or count < 2:
        raise ValueError("invalid sweep timeline")
    middle = count // 2
    return tuple(
        sorted(
            {
                0,
                1,
                max(0, middle - 1),
                middle,
                min(count - 1, middle + 1),
                count - 2,
                count - 1,
            }
        )
    )


# Historical reference retained for callers reviewing old 18-second captures.
INDICES = {mode: boundary_indices(mode, 540) for mode in ("features", "sweep")}


def validate_plan(plan, data, bundle, mode):
    """Recompute every scientific state independently of captured controller state."""
    if (
        plan["mode"] != mode
        or plan["fps"] <= 0
        or min(plan["width"], plan["height"]) <= 0
    ):
        raise ValueError("invalid review shot profile")
    boundary_indices(mode, plan["frame_count"])
    if plan["bundle_manifest_sha256"] != sha256(bundle):
        raise ValueError("review bundle differs from recording plan")
    controller = DemoController(
        data,
        DemoState(**plan["initial_state"]),
        palette_mode=plan.get("palette_mode", "shared"),
        channel_selection=plan.get("channel_selection", {}).get("mode", "all"),
    )
    if (
        "channel_selection" in plan
        and plan["channel_selection"] != controller.selection_receipt()
    ):
        raise ValueError(
            "recorded channel display selection differs from recomputed shell containment"
        )
    if "palette_sha256" in plan and plan["palette_sha256"] != {
        feature: array_hash(controller.palette_for_feature(feature))
        for feature in plan["palette_sha256"]
    }:
        raise ValueError("recorded palettes differ from current LUTs")
    timeline = VideoTimeline(
        controller.state, controller.ap_bounds_um, plan["fps"], plan["frame_count"]
    )
    expected = [
        apply_frame(controller, timeline, i) for i in range(plan["frame_count"])
    ]
    if plan["frames"] != expected:
        raise ValueError(
            "recorded scientific frame states differ from recomputed timeline"
        )
    if mode == "features" and len({f["ap_um"] for f in expected}) != 1:
        raise ValueError("feature plane moved during the shot")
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
        for descriptor in plan.get("channel_selection_artifacts", {}).values():
            checked_path(directory, descriptor)
        layouts = [f.get("layout") for f in manifest["frames"]]
        if any(layout is not None for layout in layouts):
            if any(layout is None for layout in layouts):
                raise ValueError("incomplete native layout evidence")
            validate_layouts(layouts)
            if mode == "sweep" and any(
                layout["view_matrix"] != layouts[0]["view_matrix"] for layout in layouts
            ):
                raise ValueError("sweep native camera moved")
        if layouts[0] and "presentation_scale" in layouts[0]:
            from PIL import Image

            ramp_hashes = {}
            for path, record, frame in zip(paths, manifest["frames"], frames):
                with Image.open(path) as image:
                    ramp_hash = array_hash(
                        colorbar_ramp(np.asarray(image), record["layout"])
                    )
                if ramp_hash != record["native_ramp_sha256"]:
                    raise ValueError("composed ramp differs from actual native ramp")
                feature = frame["feature"]
                if feature in ramp_hashes and ramp_hashes[feature] != ramp_hash:
                    raise ValueError("colorbar ramp moved or changed within feature")
                ramp_hashes[feature] = ramp_hash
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
        contact_sheet(
            paths,
            boundary_indices(mode, len(paths)),
            output / f"{mode}-contact-sheet.png",
        )
        selections = {"overlap": len(paths) // 2 if mode == "sweep" else 0}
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
            "scientific_states": f"all {len(paths)} recomputed and matched",
            "pngs": f"all {len(paths)} hashes, ordering, shape and PNG integrity verified",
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
        "- Features: check both feature cuts, all three colorbars, orbit speed and loop boundary.\n"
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
