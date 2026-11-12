"""Remove superseded video captures after verifying the retained delivery."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

from .data import sha256


BUILD_ROOT = Path(__file__).resolve().parents[2] / "build" / "media"
PROTECTED = {"source", "video-runtime", "ibl-datoviz-runtime", ".venv"}


def cleanup(keep, *, root=BUILD_ROOT, apply=False):
    root, keep = Path(root).resolve(), Path(keep).resolve()
    if keep.parent != root or keep == root:
        raise ValueError("keep must be a run directory directly inside build/media")
    site = keep / "site"
    receipt = json.loads((site / "delivery.json").read_text())
    files = receipt["files"]
    if not {"features.mp4", "sweep.mp4"} <= files.keys():
        raise ValueError("retained delivery must contain both videos")
    for name, digest in files.items():
        path = (site / name).resolve()
        if not path.is_relative_to(site.resolve()) or sha256(path) != digest:
            raise ValueError(f"retained delivery hash mismatch: {name}")

    targets = []

    # Do not follow symlinks or inspect copied sources / runtime environments.
    def visit(directory):
        for path in sorted(directory.iterdir()):
            if path.is_symlink() or path == keep or path.name in PROTECTED:
                continue
            if path.is_dir():
                if (path / "frames").is_dir() and (
                    (path / "capture.json").is_file() or (path / "plan.json").is_file()
                ):
                    targets.append(path)
                else:
                    visit(path)
            elif path.name.endswith((".mp4", ".mp4.json")):
                targets.append(path)

    visit(root)
    latest = root / "latest"
    if latest != keep and latest.exists() and not latest.is_symlink():
        if not latest.is_dir() or any(path not in targets for path in latest.iterdir()):
            raise ValueError("latest contains unrelated files; refusing to replace it")
    if apply:
        for path in targets:
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        # A stable pointer avoids selecting an obsolete dated run.
        if latest != keep:
            if latest.is_symlink():
                latest.unlink()
            elif latest.is_dir():
                latest.rmdir()  # Only remove the now-empty managed video directory.
            if not latest.exists():
                latest.symlink_to(keep.name, target_is_directory=True)
    return targets


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keep", required=True, type=Path)
    parser.add_argument("--apply", action="store_true", help="delete listed artifacts")
    args = parser.parse_args(argv)
    targets = cleanup(args.keep, apply=args.apply)
    for path in targets:
        print(path)
    print(f"{'Removed' if args.apply else 'Would remove'} {len(targets)} artifacts")


if __name__ == "__main__":
    main()
