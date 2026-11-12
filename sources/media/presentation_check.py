"""Focused native presentation boundaries; not transparency/depth acceptance."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .captions import annotate_frame
from .controller import DemoController
from .data import load_bundle, sha256
from .native_acceptance import _capture, _open, pixel_difference
from .presets import resolve_state
from .renderer import FEATURES, MediaRenderer, colorbar_ramp, validate_layouts
from .timeline import VideoTimeline


from .review_packet import boundary_indices


def run_check(bundle, output, width=2560, height=1440):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = load_bundle(bundle)
    result = {
        "modes": {},
        "images": {},
        "scope": "presentation only; strict real-workload draw-order failure carried forward",
    }

    def save(name, pixels):
        path = output / f"{name}.png"
        Image.fromarray(pixels).save(path)
        result["images"][path.name] = sha256(path)

    for mode, count in (("features", 360), ("sweep", 300)):
        indices = boundary_indices(mode, count)
        controller = DemoController(
            data,
            resolve_state(mode, preset="balanced")[1],
            palette_mode="feature",
            channel_selection="inside-shell",
        )
        timeline = VideoTimeline(
            controller.state, controller.ap_bounds_um, frame_count=count
        )
        renderer = MediaRenderer(
            controller, width, height, render_profile="shared-wboit"
        )
        records = []
        ramps = {}
        try:
            controller.set_state(**asdict(timeline.state_at_frame(0)))
            _open(renderer)
            for index in indices:
                controller.set_state(**asdict(timeline.state_at_frame(index)))
                renderer.update()
                pixels = _capture(renderer)
                repeated = _capture(renderer)
                if pixel_difference(pixels, repeated)["changed_pixels"]:
                    raise RuntimeError("unsettled boundary capture")
                save(
                    f"{mode}-{index:06d}",
                    annotate_frame(
                        pixels, controller.frame(), mode, renderer.layout_receipt()
                    ),
                )
                layout = renderer.layout_receipt()
                ramp = colorbar_ramp(pixels, layout).copy()
                if np.unique(ramp[..., :3].reshape(-1, 3), axis=0).shape[0] < 200:
                    raise RuntimeError(
                        "native LUT ramp is missing or has lost its colors"
                    )
                feature = controller.state.feature
                if (
                    feature in ramps
                    and pixel_difference(ramps[feature], ramp)["changed_pixels"]
                ):
                    raise RuntimeError(
                        "colorbar ramp moved or changed colors within feature"
                    )
                ramps[feature] = ramp
                records.append({"index": index, "layout": renderer.layout_receipt()})
            plots = validate_layouts([r["layout"] for r in records])
            frozen = []
            if mode == "features":
                # Diagnostic-only envelope control: feature changes cannot move
                # pixels when camera is frozen and colored families are hidden.
                controller.set_state(**asdict(timeline.state_at_frame(0)))
                renderer.point_layer.set_visible(False)
                renderer.plane_layer.set_visible(False)
                for feature in FEATURES:
                    controller.set_state(feature=feature)
                    renderer.update()
                    pixels = _capture(renderer)
                    layout = renderer.layout_receipt()
                    rect = plots["scene"]
                    x, y, w, h = (round(rect[k]) for k in ("x", "y", "width", "height"))
                    scene = pixels[y : y + h, x : x + w]
                    frozen.append((layout, scene.copy()))
                    save(f"frozen-envelope-{feature}", pixels)
                validate_layouts([r[0] for r in frozen])
                for layout, scene in frozen[1:]:
                    if layout["view_matrix"] != frozen[0][0]["view_matrix"]:
                        raise RuntimeError("feature changed native camera")
                    if pixel_difference(frozen[0][1], scene)["changed_pixels"]:
                        raise RuntimeError("feature moved actual envelope pixels")
            elif any(
                r["layout"]["view_matrix"] != records[0]["layout"]["view_matrix"]
                for r in records
            ):
                raise RuntimeError("sweep native camera moved")
            result["modes"][mode] = {
                "records": records,
                "plots": plots,
                "settling": "pixel-exact",
                "colorbar_ramp": "pixel-exact within each feature",
                "fixed_camera_envelope": "pixel-exact across all features"
                if frozen
                else "not applicable",
            }
        finally:
            renderer._release_resources()
    result["status"] = "passed-focused-native-presentation"
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=1440)
    args = parser.parse_args(argv)
    print(run_check(args.bundle, args.output, args.width, args.height)["status"])


if __name__ == "__main__":
    main()
