# List the available commands.
default:
    @just --list

# Review recorded channels and regional feature slices interactively.
[positional-arguments]
media-features *args:
    .venv/bin/python -m sources.media.launch features "$@"

# Review the linked 3D scene and predicted LF RMS slice interactively.
[positional-arguments]
media-sweep *args:
    .venv/bin/python -m sources.media.launch sweep "$@"

# Preview cleanup; add --apply to remove superseded videos and captures.
[positional-arguments]
media-clean +args:
    .venv/bin/python -m sources.media.cleanup "$@"
