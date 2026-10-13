"""Command line for the two Ephys Atlas native Python apps."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from .controller import DemoController, FEATURES
from .presets import load_presets, resolve_state, save_preset


def main(argv=None, *, mode=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        required=True,
        help="Prepared manifest from python -m media.prepare",
    )
    if mode is None:
        parser.add_argument("--mode", choices=("features", "sweep"), default="features")
    parser.add_argument("--preset", choices=tuple(load_presets()), default="balanced")
    parser.add_argument("--preset-file", type=Path, help="Load a saved visual preset")
    parser.add_argument(
        "--save-preset",
        type=Path,
        help="Export resolved launch style to a new JSON file",
    )
    parser.add_argument("--feature", choices=FEATURES)
    parser.add_argument("--ap-um", type=float)
    parser.add_argument("--point-size", type=float)
    parser.add_argument("--brain-opacity", type=float)
    parser.add_argument("--plane-opacity", type=float)
    parser.add_argument("--fade-width-um", type=float)
    parser.add_argument(
        "--play", action="store_true", help="Start feature cycling or AP sweep"
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--frames", type=int, default=0, help="Bounded startup; zero runs until closed"
    )
    parser.add_argument(
        "--describe",
        action="store_true",
        help="Validate inputs and print state without loading Datoviz",
    )
    parser.add_argument(
        "--snapshot", type=Path, help="Capture the final bounded frame as a PNG"
    )
    parser.add_argument(
        "--hide-controls", action="store_true", help="Omit the interactive GUI overlay"
    )
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.frames < 0:
        parser.error("dimensions must be positive and frame limit nonnegative")
    if args.snapshot and (args.frames == 0 or args.describe):
        parser.error("--snapshot requires --frames greater than zero and rendering")
    if args.snapshot and args.snapshot.exists():
        parser.error("snapshot destination already exists")
    selected_mode = mode or args.mode
    if selected_mode == "sweep" and args.feature not in (None, "rms_lf"):
        parser.error("the sweep demo supports rms_lf only")
    from .data import load_bundle

    data = load_bundle(args.bundle)
    try:
        preset_name, state = resolve_state(
            selected_mode,
            preset=args.preset,
            preset_file=args.preset_file,
            feature=args.feature,
            ap_um=args.ap_um,
            point_size_px=args.point_size,
            brain_opacity=args.brain_opacity,
            plane_opacity=args.plane_opacity,
            fade_width_um=args.fade_width_um,
            playing=args.play,
        )
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    controller = DemoController(data, state)
    if args.save_preset:
        try:
            save_preset(args.save_preset, controller.state, preset_name)
        except OSError as exc:
            parser.error(str(exc))
    if args.describe:
        frame = controller.frame()
        print(
            json.dumps(
                {
                    "mode": selected_mode,
                    "preset": preset_name,
                    "state": asdict(controller.state),
                    "feature": frame.feature,
                    "unit": frame.unit,
                    "channels": len(data.positions_um),
                    "ap_um": frame.ap_um,
                    "ap_bounds_um": controller.ap_bounds_um,
                    "slice_shape": list(frame.slice_rgba.shape),
                    "color_range": list(frame.color_range),
                    "provenance": data.provenance,
                },
                indent=2,
            )
        )
        return
    from .renderer import MediaRenderer

    MediaRenderer(controller, width=args.width, height=args.height).run(
        frames=args.frames, snapshot=args.snapshot, controls=not args.hide_controls
    )


if __name__ == "__main__":
    main()
