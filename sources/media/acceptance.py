"""Generate CPU scientific cases for later native transparency acceptance."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .controller import DemoController, DemoState, FEATURES
from .data import load_bundle, sha256
from .recording import array_hash, code_receipt

AP_POSITIONS_UM = (1000.0, -1200.0, -3500.0)
CAMERAS = {
    "front": (0.0, 3.0, 0.0),
    "back": (0.0, -3.0, 0.0),
    "edge": (3.0, 0.0, 0.0),
}
DRAW_ORDERS = ("points-plane", "plane-points")
REQUIRED_NATIVE_MODES = ("shared-wboit", "plane-depth-cutout")


def _json_value(value):
    """Convert dataclass values to plain JSON types without retaining arrays."""
    return json.loads(json.dumps(value))


def _case(data, mode, feature, requested_ap_um, camera_name, camera_eye, draw_order):
    state = DemoState(
        mode=mode,
        feature=feature,
        ap_um=requested_ap_um,
        camera_eye=camera_eye,
        camera_up=(0.0, 0.0, 1.0),
    )
    controller = DemoController(data, state)
    frame = controller.frame()
    channel_alpha = frame.channel_colors[..., 3]
    slice_alpha = frame.slice_rgba[..., 3]
    return {
        "case_id": (
            f"{mode}-{feature}-ap-{requested_ap_um:g}-{camera_name}-{draw_order}"
        ),
        "mode": mode,
        "feature": feature,
        "camera": camera_name,
        "draw_order": draw_order,
        "draw_order_comparison": "pending-native-capture",
        "state": _json_value(asdict(controller.state)),
        "requested_ap_um": float(requested_ap_um),
        "actual_ap_um": float(frame.ap_um),
        "color_range": [float(value) for value in frame.color_range],
        "slice_shape": list(frame.slice_rgba.shape),
        "opaque_pixel_count": int(np.count_nonzero(slice_alpha == 255)),
        "transparent_pixel_count": int(np.count_nonzero(slice_alpha == 0)),
        "partial_alpha_pixel_count": int(
            np.count_nonzero((slice_alpha > 0) & (slice_alpha < 255))
        ),
        "channel_opaque_count": int(np.count_nonzero(channel_alpha == 255)),
        "channel_transparent_count": int(np.count_nonzero(channel_alpha == 0)),
        "channel_partial_alpha_count": int(
            np.count_nonzero((channel_alpha > 0) & (channel_alpha < 255))
        ),
        "channel_rgba_sha256": array_hash(frame.channel_colors),
        "slice_rgba_sha256": array_hash(frame.slice_rgba),
        "plane_corners_sha256": array_hash(frame.plane_corners_um),
    }


def make_cases(data):
    """Describe 72 CPU-prepared scientific cases; perform no native rendering."""
    cases = []
    modes = (("features", feature) for feature in FEATURES)
    modes = [*modes, ("sweep", "rms_lf")]
    for mode, feature in modes:
        for requested_ap in AP_POSITIONS_UM:
            for camera_name, camera_eye in CAMERAS.items():
                for draw_order in DRAW_ORDERS:
                    cases.append(
                        _case(
                            data,
                            mode,
                            feature,
                            requested_ap,
                            camera_name,
                            camera_eye,
                            draw_order,
                        )
                    )
    return {
        "schema_version": "ephys-atlas-acceptance-v1",
        "status": "pending-native-profile",
        "required_native_modes": list(REQUIRED_NATIVE_MODES),
        "draw_order_comparison": (
            "pending; CPU hashes describe scientific inputs only and do not "
            "establish transparency correctness"
        ),
        "cases": cases,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        bundle_path = (
            args.bundle / "manifest.json" if args.bundle.is_dir() else args.bundle
        )
        data = load_bundle(bundle_path)
        report = make_cases(data)
        report["bundle_manifest_sha256"] = sha256(bundle_path)
        report["code"] = code_receipt(Path(__file__).parent)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
            stream.write("\n")
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Acceptance case generation failed: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
