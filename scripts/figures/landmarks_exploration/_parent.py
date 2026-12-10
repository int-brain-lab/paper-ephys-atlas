"""Put `scripts/figures` on `sys.path` so the exploration scripts can import the official figure modules.

The official landmarks figures (`landmarks.py`, `landmarks_supplementary.py`) and their helpers (`_panel_labels.py`)
live one level up; import this module before them: `import _parent  # noqa: F401`.
"""

import sys
from pathlib import Path

_FIGURES_DIR = str(Path(__file__).resolve().parents[1])
if _FIGURES_DIR not in sys.path:
    sys.path.insert(0, _FIGURES_DIR)
