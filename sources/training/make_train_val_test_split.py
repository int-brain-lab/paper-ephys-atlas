"""
Build train / val / test PID split files for the reference training scripts.

Draws a plain random 70/15/15 split over the probe insertions (PIDs) present in
an ephys-atlas features vintage, after excluding the probes the automatic QC marks bad
(``ephysatlas.fixtures.pid_qc_filter.excluded_pids()``) and any probe carrying NaN/Inf in a
feature the trainers read (--no-drop_nan_features keeps them). Splitting is by
PID, never by channel, so no probe insertion straddles two sets.

The consumers, ``Predictor.load_preset_split`` (sources/spike_ephys/classifier/
predictor.py:443) and sources/training/train_point_transformer.py, impose no
particular ratio -- they only require the three files below, with at least 2
PIDs in each. 70/15/15 is our choice.

Inputs (one of):
    --path_features DIR         an existing features directory (.../<vintage>/agg_full)
    --project / --vintage       resolved under ~/data/ephys-atlas/features and
                                downloaded from AWS via ONE if not already on disk

Outputs (in --out_dir), one PID per line:
    train.txt   ~70 % of PIDs   (gradient updates)
    val.txt     ~15 % of PIDs   (early stopping)
    test.txt    ~15 % of PIDs   (held-out evaluation)

Usage:
    python sources/training/make_train_val_test_split.py --out_dir $DATA/splits/70_15_15

    # reproduces sources/training/splits/2026_W37 byte for byte
    python sources/training/make_train_val_test_split.py --out_dir $DATA/splits/70_15_15 \\
        --path_features ~/data/ephys-atlas/features/ea_active/2026_W37/agg_full

Then point a trainer at the directory, e.g.
    PT_SPLIT_DIR=$DATA/splits/70_15_15 python sources/training/train_point_transformer.py
or the --split-dir option of sources/training/train_probe_transformer.py (which defaults to
sources/training/splits/<vintage>).
"""

from __future__ import annotations

# %% imports and configuration
import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import ephysatlas.data
import ephysatlas.features
import ephysatlas.fixtures
from spike_ephys.config import FEATURE_LIST

_logger = logging.getLogger(__name__)

# Features cache location, matching sources/examples/04_load_channel_features.py
ROOT_FEATURES = Path.home().joinpath("data", "ephys-atlas", "features")

# A split file holding a single PID makes np.loadtxt return a 0-d array, which
# blows up in load_preset_split (predictor.py:451) -- refuse to write one.
MIN_PIDS_PER_SPLIT = 2


# %% steps
def resolve_path_features(path_features: str | None, project: str, vintage: str) -> Path:
    """Return the features directory, downloading the vintage from AWS if needed.

    Args:
        path_features: explicit features directory; short-circuits everything else.
        project: ephys-atlas project name, e.g. "ea_active".
        vintage: vintage label, e.g. "2026_W09", or "latest" to resolve the newest.

    Returns:
        Path to the directory holding raw_ephys_features_denoised.pqt.
    """
    if path_features is not None:
        return Path(path_features).expanduser()

    # ONE is imported lazily and only here: reading a local vintage needs no credentials.
    from one.api import ONE

    one = ONE(base_url="https://alyx.internationalbrainlab.org", mode="remote")
    if vintage == "latest":
        vintage = ephysatlas.data.get_latest_label(one=one, project=project)
        _logger.info("resolved latest vintage: %s", vintage)

    path_features = ROOT_FEATURES.joinpath(project, vintage, "agg_full")
    if path_features.exists():
        _logger.info("using local features at %s", path_features)
        return path_features

    _logger.info("features not on disk, downloading %s / %s from AWS", project, vintage)
    return ephysatlas.data.download_tables(
        ROOT_FEATURES, label=vintage, project=project, one=one
    )


def pids_with_nan_features(path_features: Path) -> set[str]:
    """Return the PIDs holding any NaN/Inf in the feature columns the trainers read.

    The column set is the trainers' own -- ephysatlas.features.voltage_features_set
    over spike_ephys.config.FEATURE_LIST plus the planned coordinates, exactly as
    Predictor.load_data builds it (predictor.py:247) -- so a probe is only
    rejected for a feature the model actually consumes. Columns the vintage does
    not carry are intersected away here for the same reason they are there.
    Those columns straddle two tables (x/y/z_target live in channels.pqt), so
    each file is read for the subset its parquet schema advertises.
    """
    x_list = sorted(
        ephysatlas.features.voltage_features_set(list(FEATURE_LIST) + ["micro-manipulator"])
    )
    frames = []
    for name in ("raw_ephys_features_denoised.pqt", "channels.pqt"):
        file_table = path_features.joinpath(name)
        columns = [c for c in x_list if c in pq.ParquetFile(file_table).schema.names]
        if columns:
            frames.append(pd.read_parquet(file_table, columns=columns))
    # join="inner" mirrors the inner merge in read_features_from_disk: channels.pqt
    # carries probes the features table does not, and an outer join would invent
    # all-NaN rows for them and report them as defective.
    df_features = pd.concat(frames, axis=1, join="inner")
    _logger.info(
        "checking %i of the %i declared feature columns for NaN/Inf",
        df_features.shape[1],
        len(x_list),
    )

    bad = ~np.isfinite(df_features.to_numpy(dtype=float)).all(axis=1)
    return set(df_features.index.get_level_values("pid")[bad])


def read_pids(path_features: Path, drop_nan_features: bool = True) -> np.ndarray:
    """Return the unique PIDs of a features vintage, excluding the probes the QC marks bad.

    Only the (pid, channel) index is read -- columns=[] keeps the ~60 feature
    columns off the wire. We deliberately avoid
    ``ephysatlas.data.read_features_from_disk``, which constructs a
    ClassifierAtlas unconditionally (data.py:511) and so downloads Allen
    templates that a random split does not need.
    """
    file_features = path_features.joinpath("raw_ephys_features_denoised.pqt")
    assert file_features.exists(), f"features table not found: {file_features}"
    df_index = pd.read_parquet(file_features, columns=[])
    pids = df_index.index.get_level_values("pid").unique().to_numpy()
    _logger.info("%i PIDs in %s", pids.size, file_features)

    # The insertions the automatic QC marks bad on any component, as the channel-level encoder.
    excluded = set(ephysatlas.fixtures.pid_qc_filter.excluded_pids())
    keep = np.array([pid not in excluded for pid in pids])
    _logger.info(
        "excluded %i QC-bad PIDs (of %i in the filter), %i remain",
        np.sum(~keep),
        len(excluded),
        np.sum(keep),
    )
    pids = pids[keep]

    if drop_nan_features:
        defective = pids_with_nan_features(path_features)
        keep = np.array([pid not in defective for pid in pids])
        _logger.info(
            "excluded %i PIDs with NaN/Inf features, %i remain",
            np.sum(~keep),
            np.sum(keep),
        )
        pids = pids[keep]
    return pids


def split_pids(
    pids: np.ndarray, train_frac: float, val_frac: float, seed: int
) -> dict[str, np.ndarray]:
    """Shuffle PIDs and partition them into train / val / test.

    The rounding remainder goes to train, so the three splits always sum to
    ``pids.size`` exactly and val/test stay the same size as each other for
    equal fractions.
    """
    assert 0 < train_frac < 1 and 0 < val_frac < 1, "fractions must be in (0, 1)"
    test_frac = 1.0 - train_frac - val_frac
    assert test_frac > 0, f"train_frac + val_frac must be < 1 (test_frac={test_frac})"

    pids = pids.copy()
    np.random.default_rng(seed).shuffle(pids)

    n_val = int(pids.size * val_frac)
    n_test = int(pids.size * test_frac)
    splits = {
        "val": pids[:n_val],
        "test": pids[n_val:n_val + n_test],
        "train": pids[n_val + n_test:],
    }

    for name, split in splits.items():
        assert split.size >= MIN_PIDS_PER_SPLIT, (
            f"{name} would hold {split.size} PID(s); at least "
            f"{MIN_PIDS_PER_SPLIT} are needed for np.loadtxt to return a 1-d array"
        )
    return splits


def write_splits(splits: dict[str, np.ndarray], out_dir: Path, overwrite: bool) -> None:
    """Write train.txt / val.txt / test.txt, one PID per line, sorted within a file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, split in splits.items():
        file_split = out_dir.joinpath(f"{name}.txt")
        assert overwrite or not file_split.exists(), (
            f"{file_split} exists; pass --overwrite to replace this split"
        )
        np.savetxt(file_split, np.sort(split), fmt="%s")
        _logger.info("wrote %3i PIDs to %s", split.size, file_split)


# %% entry point
def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out_dir", required=True, help="directory to write the 3 files into")
    parser.add_argument("--path_features", default=None,
                        help="existing features dir; skips project/vintage resolution")
    parser.add_argument("--project", default="ea_active", help="ephys-atlas project")
    parser.add_argument("--vintage", default="latest", help='vintage label, or "latest"')
    parser.add_argument("--train_frac", type=float, default=0.70)
    parser.add_argument("--val_frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42, help="shuffle seed (default 42)")
    parser.add_argument("--drop_nan_features", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="exclude PIDs with NaN/Inf in any model feature (default: on)")
    parser.add_argument("--overwrite", action="store_true", help="replace existing split files")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    path_features = resolve_path_features(args.path_features, args.project, args.vintage)
    pids = read_pids(path_features, drop_nan_features=args.drop_nan_features)
    splits = split_pids(pids, args.train_frac, args.val_frac, args.seed)

    # Disjoint and exhaustive: a PID leaking across splits would silently
    # contaminate the held-out evaluation.
    stacked = np.concatenate(list(splits.values()))
    assert stacked.size == np.unique(stacked).size, "splits overlap"
    assert set(stacked) == set(pids), "splits do not cover every PID"

    out_dir = Path(args.out_dir).expanduser()
    write_splits(splits, out_dir, args.overwrite)
    _logger.info(
        "done -- train it with:\n"
        "    PT_SPLIT_DIR=%s python sources/training/train_point_transformer.py",
        out_dir,
    )


if __name__ == "__main__":
    main()
