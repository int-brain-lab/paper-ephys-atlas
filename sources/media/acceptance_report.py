"""Run scientific reference cases; report native acceptance as explicitly pending."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from .acceptance import REQUIRED_NATIVE_MODES, make_cases
from .data import load_bundle, sha256
from .gallery import export_gallery, reference_slices
from .recording import array_hash, code_receipt

CPU_PROFILE = "cpu-reference"
PROFILES = (CPU_PROFILE, *REQUIRED_NATIVE_MODES)
NATIVE_LIMITS = {
    "shared-wboit": (
        "Current preview uses mesh WBOIT, ordinary point alpha and a plane overlay. "
        "Shared mesh/point/plane WBOIT and native draw-order comparisons are pending."
    ),
    "plane-depth-cutout": (
        "The current sampled plane uses image-overlay rendering. Native 3D plane "
        "depth, cutout and front/back/edge comparisons are pending."
    ),
}


def _key(mode, feature, ap_um):
    return ("regional" if mode == "features" else "predicted", feature, ap_um)


def _markdown(report):
    lines = [
        "# Ephys Atlas acceptance report",
        "",
        "CPU scientific references are complete. Native acceptance remains pending.",
        "Camera poses and draw orders are case inputs only; these images are 2D CPU slices.",
        "",
        f"Requested profile: `{report['requested_profile']}`.",
        f"Cases: {len(report['cases'])}; shared slice references: {len(report['references'])}.",
        f"Bundle manifest SHA256: `{report['bundle_manifest_sha256']}`.",
        f"Git commit: `{report['code'].get('commit', 'unavailable')}`; "
        f"dirty: `{report['code'].get('dirty', 'unavailable')}`.",
        "Full scientific provenance, source hashes and case aliases are in [report.json](report.json).",
        "",
        "| Profile | Status | Evidence or remaining work |",
        "| --- | --- | --- |",
    ]
    for name, profile in report["profiles"].items():
        lines.append(f"| {name} | {profile['status']} | {profile['description']} |")
    for sheet in report["contact_sheets"]:
        lines.extend(["", f"![CPU scientific reference sheet]({sheet['path']})"])
    lines.extend(
        [
            "",
            "The shared reference IDs in each case identify reused scientific inputs.",
            "No native rendering, draw-order invariance, depth correctness or publication acceptance is claimed.",
            "",
        ]
    )
    return "\n".join(lines)


def run_report(data, bundle, output, *, profile=CPU_PROFILE, dpi=150):
    """Write a new reference report, retaining pending results for both native profiles.

    A completed CPU reference means input/image preparation succeeded, never native
    acceptance. Native profile requests produce the same reviewable evidence and
    remain unsupported. No native modules are imported by this runner.
    """
    if profile not in PROFILES:
        raise ValueError(f"unknown acceptance profile: {profile}")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or not 50 <= dpi <= 600:
        raise ValueError("report DPI must be an integer between 50 and 600")
    bundle = Path(bundle)
    output = Path(output)
    bundle_hash = sha256(bundle)
    code = code_receipt(Path(__file__).parent)
    matrix = make_cases(data)
    cases = matrix["cases"]
    positions = tuple(dict.fromkeys(case["actual_ap_um"] for case in cases))
    slices = {
        (item.representation, item.feature, item.ap_um): item
        for item in reference_slices(data, positions)
    }
    # Check the generator/reference contract before creating output artifacts.
    for case in cases:
        item = slices[_key(case["mode"], case["feature"], case["actual_ap_um"])]
        if array_hash(item.rgba) != case["slice_rgba_sha256"]:
            raise RuntimeError(
                f"scientific slice reference differs for {case['case_id']}"
            )
        if array_hash(item.corners_um) != case["plane_corners_sha256"]:
            raise RuntimeError(
                f"scientific plane geometry differs for {case['case_id']}"
            )
    output.mkdir(parents=True, exist_ok=False)
    gallery_path = export_gallery(
        data, output / "references", ap_um=positions, dpi=dpi, bundle_path=bundle
    )
    gallery = json.loads(gallery_path.read_text())
    references = []
    aliases = {}
    for index, record in enumerate(gallery["slices"]):
        key = (record["representation"], record["feature"], record["ap_um"])
        reference_id = f"slice-{index:02d}"
        aliases[key] = reference_id
        references.append(
            {
                **record,
                "reference_id": reference_id,
                "path": f"references/{record['path']}",
                "slice_rgba_sha256": array_hash(slices[key].rgba),
                "case_ids": [],
                "meaning": "2D scientific slice; camera and draw order are not rendered",
            }
        )
    by_id = {reference["reference_id"]: reference for reference in references}
    profiles = {
        CPU_PROFILE: {
            "status": "reference-complete",
            "description": "Exact controller slices composited on white; CPU scientific inputs only.",
        },
        **{
            name: {"status": "pending-unsupported-profile", "description": reason}
            for name, reason in NATIVE_LIMITS.items()
        },
    }
    for case in cases:
        reference_id = aliases[
            _key(case["mode"], case["feature"], case["actual_ap_um"])
        ]
        case["reference_id"] = reference_id
        by_id[reference_id]["case_ids"].append(case["case_id"])
        case["results"] = {
            name: {"status": result["status"], "native_capture": None}
            for name, result in profiles.items()
        }
    sheets = [
        {**record, "path": f"references/{record['path']}"}
        for record in gallery["sheets"]
    ]
    artifacts = [*references, *sheets]
    for artifact in artifacts:
        if sha256(output / artifact["path"]) != artifact["sha256"]:
            raise RuntimeError(f"reference artifact changed: {artifact['path']}")
    if sha256(bundle) != bundle_hash:
        raise RuntimeError("bundle manifest changed during report generation")
    if code_receipt(Path(__file__).parent)["files"] != code["files"]:
        raise RuntimeError("media source changed during report generation")
    report = {
        **matrix,
        "schema_version": "ephys-atlas-acceptance-report-v1",
        "status": "pending-native-profile",
        "requested_profile": profile,
        "requested_profile_status": profiles[profile]["status"],
        "native_rendering": False,
        "scientific_reference_status": "complete",
        "bundle_manifest_sha256": bundle_hash,
        "scientific_provenance": data.provenance,
        "code": code,
        "python": sys.version,
        "numpy": np.__version__,
        "reference_dependencies": gallery["dependencies"],
        "profiles": profiles,
        "references": references,
        "contact_sheets": sheets,
        "gallery": {"path": "references/gallery.json", "sha256": sha256(gallery_path)},
    }
    review_path = output / "report.md"
    review_path.write_text(_markdown(report), encoding="utf-8")
    report["review"] = {"path": review_path.name, "sha256": sha256(review_path)}
    report_path = output / "report.json"
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    return report_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default=CPU_PROFILE)
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args(argv)
    try:
        bundle = args.bundle / "manifest.json" if args.bundle.is_dir() else args.bundle
        path = run_report(
            load_bundle(bundle), bundle, args.output, profile=args.profile, dpi=args.dpi
        )
    except (OSError, ValueError, RuntimeError, ImportError) as error:
        parser.exit(1, f"Acceptance report failed: {error}\n")
    print(path)
    if args.profile != CPU_PROFILE:
        parser.exit(
            2, f"Requested profile {args.profile} remains pending and unsupported.\n"
        )


if __name__ == "__main__":
    main()
