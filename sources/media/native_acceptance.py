"""Bounded real-bundle pixel probes, not scientific or manual motion acceptance."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import importlib
import os
import sys
from pathlib import Path

import numpy as np

from .acceptance import make_cases
from .controller import DemoController, DemoState
from .data import load_bundle, sha256
from .recording import array_hash, code_receipt
from .renderer import MediaRenderer
from .timeline import VideoTimeline


def pixel_difference(first, second):
    if first.shape != second.shape or first.dtype != second.dtype:
        raise ValueError("pixel comparison requires equal shape and dtype")
    delta = np.abs(first.astype(np.int16) - second.astype(np.int16))
    return {
        "max_channel_delta": int(delta.max()),
        "changed_pixels": int(np.count_nonzero(np.any(delta, axis=-1))),
    }


def _capture(renderer):
    renderer.dvz.dvz_view_request_frame(renderer.view)
    renderer._check(renderer.dvz.dvz_view_render_once(renderer.view), "probe render")
    pixels = np.array(renderer.dvz.dvz_view_capture_rgba(renderer.view), copy=True)
    if pixels.shape != (renderer.height, renderer.width, 4) or pixels.dtype != np.uint8:
        raise RuntimeError("unexpected native probe dimensions or dtype")
    if np.all(pixels[..., :3] == 255):
        raise RuntimeError("blank native probe")
    return pixels


def _open(renderer):
    import datoviz as dvz

    renderer.dvz = dvz
    figure = renderer._prepare()
    renderer.app = renderer._required(dvz.dvz_app(renderer.scene), "probe app")
    renderer.view = renderer._required(
        dvz.dvz_view_offscreen(renderer.app, figure, renderer.width, renderer.height),
        "probe view",
    )


def run_probes(bundle, output, width=640, height=360):
    """Compare all 72 real cases and retained-update/transparent-hole controls.

    Diagnostic negative controls alter only rendered plane alpha/RGB, never the
    bundle or scientific values. They are labelled and are not review exports.
    Exact repeat captures test settling; WBOIT order tolerance is one RGBA8 LSB.
    """
    import datoviz  # noqa: F401
    from PIL import Image

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    data = load_bundle(bundle)
    context = {
        "bundle_sha256": sha256(bundle),
        "media": code_receipt(Path(__file__).parent),
        "library_sha256": sha256(os.environ["DATOVIZ_LIBRARY"]),
        "dependencies": {
            name: code_receipt(Path(importlib.import_module(name).__file__).parent)
            for name in ("datoviz", "ibl_datoviz", "ibl_anatomy")
        },
    }
    cases = make_cases(data)["cases"]
    records, images, failures = [], {}, []

    def save(name, rgba):
        path = output / f"{name}.png"
        Image.fromarray(rgba).save(path)
        images[path.name] = sha256(path)

    for case in cases:
        controller = DemoController(data, DemoState(**case["state"]))
        renderer = MediaRenderer(
            controller,
            width,
            height,
            render_profile="shared-wboit",
            reverse_order=case["draw_order"] == "plane-points",
        )
        try:
            _open(renderer)
            first, repeated = _capture(renderer), _capture(renderer)
            repeat = pixel_difference(first, repeated)
            if repeat["changed_pixels"]:
                failures.append(case["case_id"] + ": unsettled first capture")
            key = case["case_id"].rsplit("-", 2)[0]
            order = None
            if case["draw_order"] == "points-plane":
                images[key] = first
            else:
                order = pixel_difference(images.pop(key), first)
                if order["max_channel_delta"] > 1:
                    failures.append(case["case_id"] + ": order delta > 1")
            save(case["case_id"], first)
            records.append(
                {
                    **case,
                    "repeat_difference": repeat,
                    "order_difference": order,
                    "native_rgba_sha256": array_hash(first),
                    "components": renderer.component_capabilities(),
                }
            )
        finally:
            renderer._release_resources()

    # Fixed-camera retained updates: scientific state alone cannot prove pixels.
    updates = {}
    contributions = {}
    for mode in ("features", "sweep"):
        controller = DemoController(data, DemoState(mode=mode))
        renderer = MediaRenderer(
            controller, width, height, render_profile="shared-wboit"
        )
        timeline = VideoTimeline(controller.state, controller.ap_bounds_um)
        indices = (
            (0, 179, 180, 359, 360, 539)
            if mode == "features"
            else (0, 1, 269, 270, 271, 538, 539)
        )
        hashes, transitions, roi_hashes = {}, [], {}
        try:
            _open(renderer)
            for index in indices:
                state = asdict(timeline.state_at_frame(index))
                # Deliberately hold the feature camera to isolate color updates.
                state["camera_eye"] = timeline.initial.camera_eye
                controller.set_state(**state)
                renderer.update()
                first, repeated = _capture(renderer), _capture(renderer)
                if pixel_difference(first, repeated)["changed_pixels"]:
                    failures.append(f"{mode}-{index}: update did not settle")
                hashes[index] = array_hash(first)
                stop = width // 2 if mode == "sweep" else width - 110
                roi_hashes[index] = {"scene": array_hash(first[:, :stop])}
                if mode == "sweep":
                    roi_hashes[index]["prediction"] = array_hash(
                        first[:, width // 2 : width - 110]
                    )
                if mode == "features" and index == 0:
                    for name, layer in (
                        ("points", renderer.point_layer),
                        ("plane", renderer.plane_layer),
                        ("envelope", None),
                    ):
                        if layer is None:
                            renderer._check(
                                renderer.dvz.dvz_visual_set_visible(
                                    renderer.brain, False
                                ),
                                "hide envelope",
                            )
                        else:
                            layer.set_visible(False)
                        without = _capture(renderer)
                        difference = pixel_difference(
                            first[:, :stop], without[:, :stop]
                        )
                        contributions[name] = difference
                        if not difference["changed_pixels"]:
                            failures.append(name + ": missing real-scene contribution")
                        if layer is None:
                            renderer._check(
                                renderer.dvz.dvz_visual_set_visible(
                                    renderer.brain, True
                                ),
                                "restore envelope",
                            )
                        else:
                            layer.set_visible(True)
                        if pixel_difference(first, _capture(renderer))[
                            "changed_pixels"
                        ]:
                            failures.append(name + ": layer restore changed pixels")
                save(f"update-{mode}-{index:06d}", first)
                transitions.append(
                    {
                        "index": index,
                        "ap_um": controller.frame().ap_um,
                        "feature": controller.frame().feature,
                        "native_rgba_sha256": hashes[index],
                        "scientific_roi_sha256": roi_hashes[index],
                    }
                )
            pairs = (
                ((179, 180), (359, 360))
                if mode == "features"
                else ((1, 269), (271, 538))
            )
            for a, b in pairs:
                for roi in roi_hashes[a]:
                    if roi_hashes[a][roi] == roi_hashes[b][roi]:
                        failures.append(
                            f"{mode}: {roi} pixels unchanged across {a}->{b}"
                        )
            updates[mode] = transitions
        finally:
            renderer._release_resources()

    holes = []
    for camera, eye in (("front", (0, 3, 0)), ("back", (0, -3, 0))):
        controller = DemoController(data, DemoState(camera_eye=eye, plane_opacity=1))
        renderer = MediaRenderer(
            controller, width, height, render_profile="plane-depth-cutout"
        )
        try:
            _open(renderer)
            original = renderer.plane_layer.data
            baseline = _capture(renderer)
            pixels = np.array(original.rgba, copy=True)
            holes_mask = pixels[..., 3] == 0
            # Invisible texels must stay invisible despite adversarial RGB bytes.
            pixels[holes_mask, :3] = (255, 0, 255)
            renderer.plane_layer.update_pixels(pixels)
            recolored = _capture(renderer)
            invisible = pixel_difference(baseline, recolored)
            pixels[..., 3] = 0
            renderer.plane_layer.update_pixels(pixels)
            transparent = _capture(renderer)
            renderer.plane_layer.set_visible(False)
            hidden = _capture(renderer)
            zero = pixel_difference(transparent, hidden)
            renderer.plane_layer.set_visible(True)
            pixels = np.array(original.rgba, copy=True)
            pixels[holes_mask] = (255, 0, 255, 255)
            renderer.plane_layer.update_pixels(pixels)
            filled = _capture(renderer)
            sensitivity = pixel_difference(baseline, filled)
            if (
                invisible["changed_pixels"]
                or zero["changed_pixels"]
                or not sensitivity["changed_pixels"]
            ):
                failures.append(camera + ": transparent-hole probe failed")
            for name, rgba in (
                ("mask-real", baseline),
                ("zero-alpha-control", transparent),
                ("hidden-control", hidden),
                ("filled-hole-negative-control", filled),
            ):
                save(f"{camera}-{name}", rgba)
            holes.append(
                {
                    "camera": camera,
                    "transparent_texels": int(holes_mask.sum()),
                    "invisible_rgb_difference": invisible,
                    "zero_vs_hidden": zero,
                    "filled_hole_negative_control_difference": sensitivity,
                }
            )
        finally:
            renderer._release_resources()
    if (
        sha256(bundle) != context["bundle_sha256"]
        or sha256(os.environ["DATOVIZ_LIBRARY"]) != context["library_sha256"]
    ):
        raise RuntimeError("bundle or library changed during probes")
    for name, receipt in context["dependencies"].items():
        if (
            code_receipt(Path(sys.modules[name].__file__).parent)["files"]
            != receipt["files"]
        ):
            raise RuntimeError(f"{name} source changed during probes")
    if code_receipt(Path(__file__).parent)["files"] != context["media"]["files"]:
        raise RuntimeError("media source changed during probes")
    report = {
        "status": "failed" if failures else "passed-bounded-native-probes",
        "context": context,
        "cases": records,
        "retained_updates": updates,
        "real_layer_contributions": contributions,
        "transparent_holes": holes,
        "images": images,
        "failures": failures,
        "limits": [
            "Not scientific, editorial, camera or manual motion acceptance",
            "Depth implementation additionally requires geometric package native tests",
            "WBOIT order tolerance is one RGBA8 LSB; Linux selected prebuilt only",
        ],
    }
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = run_probes(args.bundle, args.output)
    print(report["status"])
    return 1 if report["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
