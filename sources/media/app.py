"""Command line for the two Ephys Atlas native Python apps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .controller import DemoController, DemoState, FEATURES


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
    parser.add_argument("--feature", choices=FEATURES, default="rms_lf")
    parser.add_argument("--ap-um", type=float, default=-1200)
    parser.add_argument("--point-size", type=float, default=2)
    parser.add_argument("--brain-opacity", type=float, default=0.08)
    parser.add_argument("--plane-opacity", type=float, default=0.65)
    parser.add_argument("--fade-width-um", type=float, default=150)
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
    args = parser.parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.frames < 0:
        parser.error("dimensions must be positive and frame limit nonnegative")
    selected_mode = mode or args.mode
    if selected_mode == "sweep" and args.feature != "rms_lf":
        parser.error("the sweep demo supports rms_lf only")
    from .data import load_bundle

    data = load_bundle(args.bundle)
    controller = DemoController(
        data,
        DemoState(
            mode=selected_mode,
            feature=args.feature,
            ap_um=args.ap_um,
            point_size_px=args.point_size,
            brain_opacity=args.brain_opacity,
            plane_opacity=args.plane_opacity,
            fade_width_um=args.fade_width_um,
            playing=args.play,
            orbit_speed_deg_s=0 if selected_mode == "sweep" else 12,
        ),
    )
    if args.describe:
        frame = controller.frame()
        print(
            json.dumps(
                {
                    "mode": selected_mode,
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
        frames=args.frames
    )


if __name__ == "__main__":
    main()
