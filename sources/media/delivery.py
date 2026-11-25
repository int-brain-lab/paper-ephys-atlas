"""Package validated video masters, informative posters and a continuous sweep loop."""

from __future__ import annotations

import argparse
import errno
import json
import os
from pathlib import Path
import shutil

from .data import sha256
from .export import _capture, export_video
from .review_packet import make_packet


def sweep_loop_indices(count):
    """Start in the middle, visit both ends and close with one normal AP step.

    Endpoints occur once each. Interior frames occur twice, once in each
    direction, preserving source speed without duplicated endpoint holds.
    """
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("sweep needs at least two integer frames")
    middle = count // 2
    return (
        list(range(middle, count))
        + list(range(count - 2, -1, -1))
        + list(range(1, middle))
    )


def _link_frame(source, destination):
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)


def make_delivery(bundle, features, sweep, output):
    """Validate originals before deriving a new website loop; preserve all masters."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("delivery directory must be new")
    features, sweep = Path(features).resolve(), Path(sweep).resolve()
    # Independent all-frame scientific, PNG, native-ramp and encoded checks.
    make_packet(bundle, features, sweep, output / "review")
    manifest, capture_hash, paths = _capture(sweep)
    plan = json.loads((sweep / "plan.json").read_text())
    feature_plan = json.loads((features / "plan.json").read_text())
    if feature_plan.get("channel_selection") != plan.get("channel_selection"):
        raise ValueError("feature and sweep display selections differ")
    indices = sweep_loop_indices(manifest["frame_count"])
    source_frames = manifest["frames"]
    loop_capture = output / "sweep"
    frame_dir = loop_capture / "frames"
    frame_dir.mkdir(parents=True)
    records = []
    for index, source_index in enumerate(indices):
        relative = f"frames/{index:06d}.png"
        _link_frame(paths[source_index], loop_capture / relative)
        records.append(
            {
                **source_frames[source_index],
                "index": index,
                "path": relative,
                "source_index": source_index,
            }
        )
    derived = {
        key: value
        for key, value in manifest.items()
        if key not in ("frames", "frame_count", "plan_sha256")
    }
    derived.update(
        {
            "frame_count": len(records),
            "frames": records,
            "derivation": {
                "kind": "middle-start-forward-reverse-loop",
                "source_capture_sha256": capture_hash,
                "source_plan_sha256": sha256(sweep / "plan.json"),
                "source_frame_indices": indices,
                "scientific_interpolation": False,
            },
        }
    )
    (loop_capture / "capture.json").write_text(json.dumps(derived, indent=2) + "\n")
    export_video(loop_capture, output / "sweep.mp4")
    shutil.copyfile(features.with_suffix(".mp4"), output / "features.mp4")
    shutil.copyfile(features.with_suffix(".mp4.json"), output / "features.mp4.json")
    shutil.copyfile(features / "frames/000000.png", output / "features-poster.png")
    shutil.copyfile(paths[indices[0]], output / "sweep-poster.png")
    selection_files = []
    if feature_plan.get("channel_selection_artifacts"):
        selection_dir = output / "channel-selection"
        selection_dir.mkdir()
        for name in feature_plan["channel_selection_artifacts"]:
            destination = selection_dir / name
            shutil.copyfile(features / name, destination)
            selection_files.append(destination)
    # This proves temporal continuity of recorded scientific states, including
    # the last-to-first seam, independently of the codec's GOP structure.
    cyclic = indices + indices[:1]
    assert all(abs(b - a) == 1 for a, b in zip(cyclic, cyclic[1:]))
    positions = [plan["frames"][i]["ap_um"] for i in cyclic]
    feature_step = 360 / feature_plan["frame_count"]
    result = {
        "schema_version": "ephys-atlas-web-delivery-v1",
        "channel_selection": plan.get("channel_selection"),
        "sweep": {
            "source_frame_count": len(source_frames),
            "frame_count": len(indices),
            "fps": manifest["fps"],
            "duration_s": len(indices) / manifest["fps"],
            "first_source_frame": indices[0],
            "last_source_frame": indices[-1],
            "poster_source_frame": indices[0],
            "max_adjacent_ap_step_um": max(
                abs(b - a) for a, b in zip(positions, positions[1:])
            ),
            "seam_ap_step_um": abs(positions[-1] - positions[-2]),
            "all_source_steps_including_seam": "adjacent original frames",
            "interpolated_scientific_frames": 0,
        },
        "features": {
            "unchanged_master": True,
            "orbit_step_degrees": feature_step,
            "seam_orbit_step_degrees": feature_step,
            "seam_feature_change": "Inferno spike amplitude to Viridis LF RMS",
        },
        "files": {
            str(p.relative_to(output)): sha256(p)
            for p in [*[p for p in output.iterdir() if p.is_file()], *selection_files]
        },
        "visual_motion_acceptance": "technical continuity checked; subjective playback review separate",
    }
    (output / "delivery.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "index.html").write_text("""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>ElectRA video preview</title>
<style>body{font:16px system-ui;margin:32px;color:#004d89}main{max-width:1280px;margin:auto}
video{display:block;width:640px;max-width:100%;height:auto}section{margin:32px 0}label{display:block;margin:16px 0}</style>
<main><h1>ElectRA</h1>
<p>Electrophysiology Reference Atlas</p>
<label>Preview width <select id="size"><option>640</option><option>960</option><option>1280</option></select> px</label>
<section><h2>Regional features</h2><video controls loop playsinline preload="none" width="2560" height="1440" poster="features-poster.png" src="features.mp4"></video></section>
<section><h2>Recorded and predicted LF RMS</h2><video controls loop playsinline preload="none" width="2560" height="1440" poster="sweep-poster.png" src="sweep.mp4"></video></section>
</main><script>document.querySelector('#size').addEventListener('change',e=>{document.querySelectorAll('video').forEach(v=>v.style.width=e.target.value+'px')});</script></html>
""")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bundle", "features", "sweep", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args(argv)
    result = make_delivery(args.bundle, args.features, args.sweep, args.output)
    # Local iteration retention: only prune once the new site is complete.
    from .cleanup import BUILD_ROOT, cleanup

    output = args.output.resolve()
    if output.name == "site" and output.parent.parent == BUILD_ROOT:
        if not all(
            path.resolve().is_relative_to(output.parent)
            for path in (args.features, args.sweep)
        ):
            raise ValueError("captures must share the delivery run before cleanup")
        cleanup(output.parent, apply=True)
    print(json.dumps(result["sweep"], indent=2))


if __name__ == "__main__":
    main()
