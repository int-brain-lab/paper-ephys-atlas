"""Default local working directories for the paper scripts.

Everything a script downloads is stored under :data:`DATA_DIR` and everything it produces (trained
checkpoints, release directories, figures, diagnostics) under :data:`RESULTS_DIR`. Both default to
directories *outside* the repository, ``~/ephys-atlas/data`` and ``~/ephys-atlas/results``, so no
run writes into the source tree. Redirect them with the ``EPHYS_ATLAS_DATA_DIR`` and
``EPHYS_ATLAS_RESULTS_DIR`` environment variables (the unit-level model in ``ephysatlas`` reads the
same variables), or pass explicit paths to the scripts.
"""

import os
from pathlib import Path

DATA_DIR = Path(os.environ.get("EPHYS_ATLAS_DATA_DIR", Path.home().joinpath("ephys-atlas", "data")))
RESULTS_DIR = Path(
    os.environ.get("EPHYS_ATLAS_RESULTS_DIR", Path.home().joinpath("ephys-atlas", "results"))
)
