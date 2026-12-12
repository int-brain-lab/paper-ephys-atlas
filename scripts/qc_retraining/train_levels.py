"""Retrain the channel-level model on the automatic split, once per QC level (STAR Methods, Choice
of the level).

Models: ``none`` (no QC: every training and validation insertion of the split) and ``L1``..``L5``
(the training and validation insertions that pass that level, ``qc_levels.pqt`` of ibleatools
scripts/build_pid_qc_filter.py). The test set is
the split's 210 test insertions, never trained on; scores on subsets of it come from score_levels.py.
The context volumes are those of the released model (atlas-derived, no electrophysiology), the
architecture and settings are the release's, one seed per model, and the probe-confidence model is
not trained (it plays no part in R2 or in the alignment path).

Outputs under OUT_DIR (outside the repository).  python train_levels.py [--models none L1 ...] [--seed 0]
"""

import argparse
import functools
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

# %% Settings ------------------------------------------------------------------------------------
from ephys_atlas.paths import RESULTS_DIR

VINTAGE = "2026_W50"  # feature release the models are trained on
# The QC levels were computed on 2026_W42; 2026_W50 has the same insertions and QC.
QC_DIR = RESULTS_DIR / "qc" / "2026_W42"
QC_TABLE = QC_DIR / "qc_levels.pqt"  # ibleatools scripts/build_pid_qc_filter.py
MODEL_TAG = "1.0.0"  # the version of the released models whose settings are retrained
OUT_DIR = QC_DIR / f"retrain_levels_{MODEL_TAG}"  # one release directory per model
CONTEXT_RELEASE = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{MODEL_TAG}_encoder"  # context volumes
PAPER_SCRIPTS = Path(__file__).resolve().parents[1]
MODELS = ("none", "L1", "L2", "L3", "L4", "L5")
HERE = OUT_DIR


def manifests() -> dict:
    sys.path.insert(0, str(PAPER_SCRIPTS))
    from ephysatlas.alignment.data import ChannelDataset
    from make_release_split import OUT_DIR as SPLIT_DIR, SEED, insertion_sessions, session_split

    pids = sorted(map(str, ChannelDataset.load(VINTAGE, exclude_pids=[]).pids))
    split = session_split(pids, insertion_sessions(pids, cache=SPLIT_DIR / f"sessions_{VINTAGE}.csv"))
    split["seed"] = SEED
    lab = pd.read_parquet(QC_TABLE)
    out = {}
    for m in MODELS:
        bad = set() if m == "none" else set(lab.index[lab[f"{m}_bad"]])
        out[m] = dict(
            train_pids=[p for p in split["train_pids"] if p not in bad],
            validation_pids=[p for p in split["validation_pids"] if p not in bad],
            test_pids=list(split["test_pids"]),
            excluded_pids=sorted(bad),
            source=f"automatic split; QC level {m}",
            seed=split["seed"],
        )
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / "manifests.json").write_text(
        json.dumps({m: {k: (len(v) if isinstance(v, list) else v) for k, v in d.items()} for m, d in out.items()},
                   indent=1)
    )
    return out


def run(name: str, manifest: dict, seed: int) -> Path:
    sys.path.insert(0, str(PAPER_SCRIPTS))
    import run_channel_model as rcm

    import ephys_atlas.release as release
    import ephysatlas.spatial_encoder.model as sem
    import ephysatlas.spatial_encoder.utils as seu

    original_split = rcm._frozen_split

    def frozen_split(release_dir, revision):
        _, context_dir = original_split(release_dir, revision)
        return dict(manifest), context_dir

    rcm._frozen_split = frozen_split
    if not hasattr(seu.LoadInsertionData, "func"):
        seu.LoadInsertionData = functools.partial(seu.LoadInsertionData, exclude_pids=[])
    sem.build_probe_confidence_datasets = lambda **kw: (None, None, {"skipped": True})
    sem.train_probe_confidence_model = lambda conf_model, **kw: (conf_model, {"skipped": True}, None)
    sem.evaluate_probe_confidence_model = lambda **kw: {"acc": float("nan"), "cm": [], "labels": []}
    original_write = release.write_spatial_release

    def write_without_confidence(*args, **kw):
        kw["conf_model"] = None
        return original_write(*args, **kw)

    release.write_spatial_release = write_without_confidence
    rcm.results_dir = HERE / name
    rcm.data_dir = rcm.DATA_DIR
    import torch
    from ephysatlas.spatial_encoder.utils import get_device

    cfg = rcm.TrainConfig()
    cfg.seed = seed
    t0 = time.time()
    path = rcm.train(VINTAGE, torch.device(get_device()), cfg, frozen_release=str(CONTEXT_RELEASE),
                     release_tag=MODEL_TAG)
    rcm.package_and_publish(path, VINTAGE, upload=False, release_tag=MODEL_TAG)
    logging.getLogger(__name__).info(f"{name}: {path} in {time.time() - t0:.0f} s")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=list(MODELS))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    sets = manifests()
    for m in args.models:
        name = f"{m}_s{args.seed}"
        done = HERE / name / "releases" / "ea-encoder-channel" / f"{MODEL_TAG}_encoder" / "checksums.json"
        if done.exists():
            print(f"{name}: already trained", flush=True)
            continue
        print(f"=== {name}: train {len(sets[m]['train_pids'])}, validation {len(sets[m]['validation_pids'])} ===",
              flush=True)
        run(name, sets[m], args.seed)


if __name__ == "__main__":
    main()
