"""CPU-only visual presets: scalar data, color ranges and AP stay independent."""

from dataclasses import asdict, replace
import json
from pathlib import Path

from .controller import DemoState

STYLE_FIELDS = (
    "camera_eye",
    "camera_up",
    "point_size_px",
    "brain_opacity",
    "plane_opacity",
    "fade_width_um",
)


def validate_style(style):
    if not isinstance(style, dict) or set(style) - set(STYLE_FIELDS):
        raise ValueError("preset contains unknown or non-visual parameters")
    if set(style) != set(STYLE_FIELDS):
        raise ValueError("preset must specify every visual parameter")
    state = DemoState(**style)
    return {key: getattr(state, key) for key in STYLE_FIELDS}


def load_presets():
    payload = json.loads(Path(__file__).with_name("presets.json").read_text())
    if payload.get("schema_version") != 1:
        raise ValueError("unsupported preset schema")
    return {name: validate_style(style) for name, style in payload["presets"].items()}


def load_preset(path):
    payload = json.loads(Path(path).read_text())
    if (
        set(payload) != {"schema_version", "name", "style"}
        or payload["schema_version"] != 1
    ):
        raise ValueError("unsupported saved preset schema")
    if not isinstance(payload["name"], str) or not payload["name"].strip():
        raise ValueError("preset name must be nonempty")
    return payload["name"], validate_style(payload["style"])


def save_preset(path, state, name="custom"):
    # Only explicitly requested paths are written; refuse accidental overwrite.
    style = {key: asdict(state)[key] for key in STYLE_FIELDS}
    payload = {"schema_version": 1, "name": name, "style": validate_style(style)}
    with Path(path).open("x") as stream:
        json.dump(payload, stream, indent=2, allow_nan=False)
        stream.write("\n")


def resolve_state(mode, *, preset="balanced", preset_file=None, **overrides):
    """Explicit CLI values override a preset, which overrides mode defaults."""
    name, style = (
        load_preset(preset_file) if preset_file else (preset, load_presets()[preset])
    )
    state = DemoState(mode=mode, orbit_speed_deg_s=0 if mode == "sweep" else 12)
    state = replace(state, **style)
    state = replace(
        state, **{key: value for key, value in overrides.items() if value is not None}
    )
    return name, state
