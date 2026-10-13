"""The runtime launcher forwards arguments as data and preserves the environment."""

import hashlib
from pathlib import Path

import pytest

from media.launch import launch_command


def runtime(tmp_path):
    config = {}
    for key in ("python", "library", "bundle"):
        path = tmp_path / f"{key} with spaces"
        path.write_bytes(b"test")
        config[key] = str(path)
    for key, relative in (
        ("datoviz_root", "datoviz/__init__.py"),
        ("ibl_datoviz_root", "ibl_datoviz/__init__.py"),
        ("anatomy_root", "src/ibl_anatomy/__init__.py"),
    ):
        path = tmp_path / key
        module = path / relative
        module.parent.mkdir(parents=True)
        module.write_text("")
        config[key] = str(path)
    config["library_sha256"] = hashlib.sha256(b"test").hexdigest()
    return config


def test_launch_forwards_arguments_without_shell_interpolation(tmp_path):
    config = runtime(tmp_path)
    arguments = ["--feature", "rms_lf", "--describe", "literal $(not a command)"]
    original = {"KEEP_ME": "value", "PYTHONPATH": "existing path"}
    command, env = launch_command(config, "features", arguments, environment=original)
    assert command[-4:] == arguments
    assert command[2] == "media.features"
    assert env["KEEP_ME"] == "value"
    assert env["PYTHONPATH"].endswith("existing path")
    assert env["DATOVIZ_LIBRARY"] == config["library"]
    assert original == {"KEEP_ME": "value", "PYTHONPATH": "existing path"}


def test_changed_native_library_requires_new_receipt(tmp_path):
    config = runtime(tmp_path)
    config["library_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="native library changed"):
        launch_command(config, "sweep")


def test_virtualenv_python_symlink_is_preserved(tmp_path):
    config = runtime(tmp_path)
    executable = Path(config["python"])
    symlink = tmp_path / "venv/bin/python"
    symlink.parent.mkdir(parents=True)
    symlink.symlink_to(executable)
    config["python"] = str(symlink)
    command, _ = launch_command(config, "features")
    assert command[0] == str(symlink)
