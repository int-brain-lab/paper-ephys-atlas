"""Launch a prepared app using an explicitly configured local native runtime.

This module uses only the standard library; it never installs or builds anything.
The runtime JSON belongs under ignored build/, not in version control.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def launch_command(config, mode, arguments=(), *, environment=None):
    config = {**config}
    paths = {
        name: Path(config[name]).expanduser().resolve()
        for name in (
            "python",
            "datoviz_root",
            "ibl_datoviz_root",
            "anatomy_root",
            "library",
            "bundle",
        )
    }
    # Preserve a venv's executable path: resolving its symlink loses pyvenv.cfg.
    paths["python"] = Path(config["python"]).expanduser().absolute()
    for name in ("python", "library", "bundle"):
        if not paths[name].is_file():
            raise ValueError(f"configured {name} file does not exist: {paths[name]}")
    for name, relative in (
        ("datoviz_root", "datoviz/__init__.py"),
        ("ibl_datoviz_root", "ibl_datoviz/__init__.py"),
        ("anatomy_root", "src/ibl_anatomy/__init__.py"),
    ):
        if not (paths[name] / relative).is_file():
            raise ValueError(f"configured {name} is not a source checkout")
    expected_hash = config.get("library_sha256")
    if (
        expected_hash
        and hashlib.sha256(paths["library"].read_bytes()).hexdigest() != expected_hash
    ):
        raise ValueError(
            "native library changed since runtime configuration; review the pairing and update its receipt"
        )
    expected_commit = config.get("datoviz_commit")
    if expected_commit:
        actual = subprocess.check_output(
            ["git", "-C", str(paths["datoviz_root"]), "rev-parse", "HEAD"], text=True
        ).strip()
        if actual != expected_commit:
            raise ValueError(
                "Datoviz source changed since runtime configuration; review the pairing and update its receipt"
            )
    env = dict(os.environ if environment is None else environment)
    source_root = Path(__file__).resolve().parents[1]
    python_paths = [
        source_root,
        paths["datoviz_root"],
        paths["ibl_datoviz_root"],
        paths["anatomy_root"] / "src",
    ]
    if env.get("PYTHONPATH"):
        python_paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(str(p) for p in python_paths)
    env["DATOVIZ_LIBRARY"] = str(paths["library"])
    command = [
        str(paths["python"]),
        "-m",
        f"media.{mode}",
        "--bundle",
        str(paths["bundle"]),
        *arguments,
    ]
    return command, env


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=(
            "features",
            "sweep",
            "recording",
            "native_acceptance",
            "presentation_check",
            "transparency_capture",
        ),
    )
    parser.add_argument("--config", type=Path, default=Path("build/media/runtime.json"))
    args, rest = parser.parse_known_args(argv)
    try:
        command, env = launch_command(
            json.loads(args.config.read_text()), args.mode, rest
        )
        result = subprocess.run(command, env=env, check=False)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Launch failed: {error}\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
