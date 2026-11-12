"""Plan deterministic videos on CPU, or capture explicitly limited native previews."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from numbers import Integral
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .controller import FEATURES, DemoController
from .data import load_bundle, sha256
from .presets import load_presets, resolve_state
from .timeline import VideoTimeline


def array_hash(array):
    """Include shape and dtype so equal bytes with different meanings differ."""
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f"{array.dtype}:{array.shape}".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def apply_frame(controller, timeline, index):
    controller.set_state(**asdict(timeline.state_at_frame(index)))
    return describe_frame(controller, timeline, index)


def describe_frame(controller, timeline, index):
    """Observe current state without correcting it to the requested frame."""
    frame = controller.frame()
    return {
        "index": int(index),
        "timestamp_s": index / timeline.fps,
        "requested_ap_um": timeline.state_at_frame(index).ap_um,
        "ap_um": frame.ap_um,
        "feature": frame.feature,
        "unit": frame.unit,
        "color_range": list(frame.color_range),
        "camera_eye": list(controller.state.camera_eye),
        "camera_up": list(controller.state.camera_up),
        "channel_rgba_sha256": array_hash(frame.channel_colors),
        "slice_rgba_sha256": array_hash(frame.slice_rgba),
        "plane_corners_sha256": array_hash(frame.plane_corners_um),
    }


def code_receipt(directory):
    """Record actual Python bytes as well as Git context, including dirty trees."""
    directory = Path(directory)
    from .presentation import asset_receipt

    receipt = {
        "presentation_assets": asset_receipt()
        if directory.resolve() == Path(__file__).parent.resolve()
        else [],
        "files": {
            p.relative_to(directory).as_posix(): sha256(p)
            for p in sorted(directory.rglob("*.py"))
        },
    }
    try:
        receipt["commit"] = subprocess.check_output(
            ["git", "-C", str(directory), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        receipt["dirty"] = bool(
            subprocess.check_output(
                ["git", "-C", str(directory), "status", "--porcelain"],
                text=True,
                stderr=subprocess.DEVNULL,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError):
        pass
    return receipt


def make_plan(controller, timeline, bundle, width, height):
    """Prepare every requested scientific frame without importing Datoviz."""
    if min(width, height) <= 0:
        raise ValueError("dimensions must be positive")
    from .presentation import text_engine_receipt

    return {
        "schema_version": "ephys-atlas-video-plan-v1",
        "text_engine": text_engine_receipt(),
        "status": "provisional",
        "mode": timeline.initial.mode,
        "fps": timeline.fps,
        "width": width,
        "height": height,
        "frame_count": timeline.frame_count,
        "duration_s": timeline.duration_s,
        "initial_state": json.loads(json.dumps(asdict(timeline.initial))),
        "ap_bounds_um": list(timeline.ap_bounds_um),
        "acceptance_indices": list(timeline.acceptance_indices()),
        "bundle_manifest_sha256": sha256(bundle),
        "scientific_provenance": controller.data.provenance,
        "channel_selection": controller.selection_receipt(),
        "palette_mode": controller.palette_mode,
        "palette_sha256": {
            feature: array_hash(controller.palette_for_feature(feature))
            for feature in FEATURES
        },
        "code": code_receipt(Path(__file__).parent),
        "python": sys.version,
        "numpy": np.__version__,
        "frames": [
            apply_frame(controller, timeline, i) for i in range(timeline.frame_count)
        ],
        "pending": [
            "final paper snapshot and captions",
            "visual design acceptance",
            "shared mesh/point/plane WBOIT",
            "3D plane depth and cutout acceptance",
        ],
    }


def capture_preview(renderer, timeline, plan, output):
    """Capture supported preview behavior, preserving all known production gates."""
    from PIL import Image

    from .captions import annotate_frame
    from .renderer import colorbar_ramp, validate_layouts

    directory = Path(output)
    frames_dir = directory / "frames"
    frames_dir.mkdir()  # Never reuse an earlier sequence.
    records = []
    dependency_receipts = None
    library = os.environ.get("DATOVIZ_LIBRARY")
    library_hash = sha256(library) if library else None
    ramp_hashes = {}
    iterator = renderer.capture_frames(timeline)
    try:
        for index, rgba in iterator:
            if dependency_receipts is None:
                dependency_receipts = {
                    name: code_receipt(Path(sys.modules[name].__file__).parent)
                    for name in ("datoviz", "ibl_datoviz", "ibl_anatomy")
                    if name in sys.modules
                }
            if (
                isinstance(index, bool)
                or not isinstance(index, Integral)
                or index != len(records)
                or index >= plan["frame_count"]
            ):
                raise RuntimeError(
                    "capture frame indices must be contiguous and ordered"
                )
            if (
                rgba.shape != (plan["height"], plan["width"], 4)
                or rgba.dtype != np.uint8
            ):
                raise RuntimeError("capture dimensions or dtype differ from the plan")
            actual = describe_frame(renderer.controller, timeline, index)
            if actual != plan["frames"][index]:
                raise RuntimeError(f"scientific state changed at frame {index}")
            layout = (
                renderer.layout_receipt()
                if hasattr(renderer, "layout_receipt")
                else None
            )
            if layout is not None:
                validate_layouts([records[0]["layout"] if records else layout, layout])
            ramp_hash = None
            if layout is not None and "presentation_scale" in layout:
                ramp_hash = array_hash(colorbar_ramp(rgba, layout))
                feature = actual["feature"]
                if feature in ramp_hashes and ramp_hash != ramp_hashes[feature]:
                    raise RuntimeError(f"native colorbar ramp changed at frame {index}")
                ramp_hashes[feature] = ramp_hash
                if (
                    timeline.initial.mode == "sweep"
                    and records
                    and layout["view_matrix"] != records[0]["layout"]["view_matrix"]
                ):
                    raise RuntimeError(f"sweep camera changed at frame {index}")
            path = frames_dir / f"{index:06d}.png"
            native_hash = array_hash(rgba)
            rgba = annotate_frame(
                rgba, renderer.controller.frame(), timeline.initial.mode, layout
            )
            Image.fromarray(rgba).save(path)
            records.append(
                {
                    "index": int(index),
                    "path": f"frames/{path.name}",
                    "sha256": sha256(path),
                    "native_rgba_sha256": native_hash,
                    "native_ramp_sha256": ramp_hash,
                    "layout": layout,
                }
            )
    finally:
        if hasattr(iterator, "close"):
            iterator.close()
    if len(records) != plan["frame_count"]:
        raise RuntimeError("capture did not produce the requested frame count")
    actual_code = code_receipt(Path(__file__).parent)
    if actual_code["files"] != plan["code"]["files"]:
        raise RuntimeError("media source changed during recording")
    if actual_code.get("presentation_assets") != plan["code"].get(
        "presentation_assets"
    ):
        raise RuntimeError("presentation assets changed during recording")
    for name, receipt in dependency_receipts.items():
        if (
            code_receipt(Path(sys.modules[name].__file__).parent)["files"]
            != receipt["files"]
        ):
            raise RuntimeError(f"{name} source changed during recording")
    if library and sha256(library) != library_hash:
        raise RuntimeError("native library changed during recording")
    return {
        "schema_version": "ephys-atlas-capture-v1",
        "status": "preview",
        "fps": plan["fps"],
        "width": plan["width"],
        "height": plan["height"],
        "frame_count": plan["frame_count"],
        "frames": records,
        "plan_sha256": sha256(directory / "plan.json"),
        "channel_selection": plan.get("channel_selection"),
        "pending": plan["pending"],
        "capture_barrier": "owner-thread updates, render_once READY, synchronous RGBA readback",
        "captions": "provisional panel identifiers and snapped AP; scientific signoff pending",
        "library_sha256": library_hash,
        "components": renderer.component_capabilities(),
        "dependencies": dependency_receipts,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--mode", choices=("features", "sweep"), default="features")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", choices=tuple(load_presets()), default="balanced")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frame-count", type=int, default=None)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=1440)
    from .renderer import RENDER_PROFILES

    parser.add_argument(
        "--render-profile", choices=RENDER_PROFILES, default="legacy-preview"
    )
    parser.add_argument(
        "--palette-mode", choices=("shared", "feature"), default="feature"
    )
    parser.add_argument(
        "--channel-selection", choices=("all", "inside-shell"), default="inside-shell"
    )
    identity = parser.add_mutually_exclusive_group()
    identity.add_argument("--channel-source", type=Path)
    identity.add_argument("--selection-record", type=Path)
    parser.add_argument("--reverse-order", action="store_true")
    parser.add_argument("--capture-preview", action="store_true")
    args = parser.parse_args(argv)
    try:
        bundle = args.bundle / "manifest.json" if args.bundle.is_dir() else args.bundle
        controller = DemoController(
            load_bundle(bundle),
            resolve_state(args.mode, preset=args.preset)[1],
            palette_mode=args.palette_mode,
            channel_selection=args.channel_selection,
        )
        timeline = VideoTimeline(
            controller.state,
            controller.ap_bounds_um,
            args.fps,
            args.frame_count
            if args.frame_count is not None
            else (360 if args.mode == "features" else 300),
        )
        if (
            args.channel_selection == "inside-shell"
            and args.channel_source is None
            and args.selection_record is None
        ):
            raise ValueError(
                "inside-shell recording requires --channel-source or --selection-record for excluded identities"
            )
        plan = make_plan(controller, timeline, bundle, args.width, args.height)
        args.output.mkdir(parents=True, exist_ok=False)
        if args.channel_source is not None:
            from .selection import write_selection

            plan["channel_selection_artifacts"] = write_selection(
                args.output, controller, args.channel_source
            )
        elif args.selection_record is not None:
            from .selection import copy_selection

            plan["channel_selection_artifacts"] = copy_selection(
                args.output, controller, args.selection_record
            )
        (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
        if args.capture_preview:
            from .renderer import MediaRenderer

            renderer = MediaRenderer(
                controller,
                args.width,
                args.height,
                render_profile=args.render_profile,
                reverse_order=args.reverse_order,
            )
            capture = capture_preview(renderer, timeline, plan, args.output)
            (args.output / "capture.json").write_text(
                json.dumps(capture, indent=2) + "\n"
            )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Recording failed: {error}\n")
    print(args.output / ("capture.json" if args.capture_preview else "plan.json"))


if __name__ == "__main__":
    main()
