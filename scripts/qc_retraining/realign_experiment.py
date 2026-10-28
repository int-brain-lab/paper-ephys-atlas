"""Does re-aligning the training insertions with the auto-alignment improve the atlas?

Every training and validation insertion of the 2026_W44 channel-level release is moved to the
positions the histology auto-alignment gives it, the channel-level model is retrained on these
positions (same split, settings and seed as the release), and it is scored on the same 180 held-out
test insertions, at their recorded positions: held-out R2, and the auto-alignment of the test
insertions against their recorded positions.

Two re-alignments:
- ``crossfit``: each training insertion is aligned by a model trained without it (3 folds of the
  training sessions; each fold model is trained on the other two folds, same validation set), and
  each validation insertion by the release model (validation insertions are never trained on);
- ``insample``: every insertion aligned by the release model itself, as one would re-align a
  dataset with the model trained on it. Its alignments of training insertions are in-sample.

Stages (cached, resumable):  python realign_experiment.py [--stages folds align retrain score]
"""

import argparse
import functools
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR as RESULTS

# %% Settings ------------------------------------------------------------------------------------
HERE =RESULTS / "alignment" / "realign_training_2026_W44"  # outputs (outside the repository)
VINTAGE = "2026_W42"  # feature release
RELEASE = RESULTS / "releases" / "ea-encoder-channel" / "2026_W44_encoder"
CONTEXT_RELEASE = RESULTS / "releases" / "ea-encoder-channel" / "2026_W42_encoder"  # same volumes
SPLIT = RESULTS / "releases" / "splits" / "split_2026_W44.json"
PAPER_SCRIPTS = Path(__file__).resolve().parents[1]
N_FOLDS = 3
SEED = 0
REL = Path("releases") / "ea-encoder-channel" / f"{VINTAGE}_encoder"
_log = logging.getLogger("realign")


def load_split() -> dict:
    return json.loads(SPLIT.read_text())


def folds(split: dict) -> list:
    """The training insertions in N_FOLDS folds of whole sessions (seeded)."""
    from ephysatlas.qc.data import insertion_sessions

    train = split["train_pids"]
    eid = insertion_sessions(train, cache=SPLIT.parent / f"sessions_{VINTAGE}.csv")
    sessions = sorted({eid[p] for p in train})
    order = np.random.default_rng(SEED).permutation(len(sessions))
    fold_of = {sessions[i]: k % N_FOLDS for k, i in enumerate(order)}
    return [sorted(p for p in train if fold_of[eid[p]] == f) for f in range(N_FOLDS)]


def patched_training(manifest: dict, positions: dict = None):
    """Make the release's training script train on ``manifest`` (reusing the context volumes),
    without the probe-confidence model, and with ``positions`` ({pid: [C, 3]}) replacing the
    recorded positions of those insertions."""
    sys.path.insert(0, str(PAPER_SCRIPTS))
    import run_channel_model as rcm

    import ephys_atlas.release as release
    import ephysatlas.spatial_encoder.model as sem
    import ephysatlas.spatial_encoder.utils as seu

    original_split = getattr(rcm, "_original_frozen_split", rcm._frozen_split)
    rcm._original_frozen_split = original_split
    rcm._frozen_split = lambda r, v: (dict(manifest), original_split(r, v)[1])
    base = getattr(seu, "_original_LoadInsertionData", seu.LoadInsertionData)
    seu._original_LoadInsertionData = base

    def load(*args, exclude_pids=None, **kwargs):
        pids, ephys, xyz, planned = base(*args, exclude_pids=[], **kwargs)
        if positions:
            xyz = np.array(xyz, copy=True)
            n = 0
            for i, pid in enumerate(map(str, pids)):
                if pid in positions:
                    xyz[i] = positions[pid]
                    n += 1
            _log.info(f"{n} insertions at their auto-aligned positions")
        return pids, ephys, xyz, planned

    seu.LoadInsertionData = load
    sem.build_probe_confidence_datasets = lambda **kw: (None, None, {"skipped": True})
    sem.train_probe_confidence_model = lambda conf_model, **kw: (conf_model, {"skipped": True}, None)
    sem.evaluate_probe_confidence_model = lambda **kw: {"acc": float("nan"), "cm": [], "labels": []}
    write = getattr(release, "_original_write", release.write_spatial_release)
    release._original_write = write
    release.write_spatial_release = lambda *a, **kw: write(*a, **{**kw, "conf_model": None})
    return rcm


def train_model(name: str, manifest: dict, positions: dict = None) -> Path:
    path = HERE / name / REL
    if (path / "checksums.json").exists():
        return path
    rcm = patched_training(manifest, positions)
    import torch
    from ephysatlas.spatial_encoder.utils import get_device

    rcm.results_dir = HERE / name
    cfg = rcm.TrainConfig()
    cfg.seed = SEED
    t0 = time.time()
    out = rcm.train(VINTAGE, torch.device(get_device()), cfg, frozen_release=str(CONTEXT_RELEASE),
                    frozen_revision=VINTAGE)
    rcm.package_and_publish(out, VINTAGE, upload=False)
    _log.info(f"{name} trained in {time.time() - t0:.0f} s")
    return out


def align(name: str, model_dir: Path, pids: list) -> pd.DataFrame:
    from ephysatlas.alignment.runner import RunSettings, run_alignments

    csv = run_alignments(pids, RunSettings(out_dir=HERE / "alignment" / name, methods=("histology",), trace="picks",
                                           vintage=VINTAGE, channel_repo_id=str(model_dir), exclude_pids=[]))
    return pd.read_csv(csv)


def auto_positions(name: str) -> dict:
    from ephysatlas.alignment.result import AlignmentResult

    out = {}
    for f in (HERE / "alignment" / name / "results" / "histology").glob("*.npz"):
        out[f.stem] = np.asarray(AlignmentResult.load(f).channel_xyz, dtype=np.float32)
    return out


def stage_folds(split):
    for f, fold in enumerate(folds(split)):
        rest = sorted(set(split["train_pids"]) - set(fold))
        m = dict(train_pids=rest, validation_pids=split["validation_pids"], test_pids=split["test_pids"],
                 source=f"realignment fold model {f}: training sessions minus fold {f}", seed=SEED)
        _log.info(f"fold {f}: {len(fold)} held out, {len(rest)} trained")
        train_model(f"fold{f}", m)


def stage_align(split):
    for f, fold in enumerate(folds(split)):
        align(f"crossfit_fold{f}", HERE / f"fold{f}" / REL, fold)
    align("crossfit_validation", RELEASE, split["validation_pids"])
    align("insample", RELEASE, split["train_pids"] + split["validation_pids"])


def stage_retrain(split):
    m = {k: split[k] for k in ("train_pids", "validation_pids", "test_pids")}
    cross = {}
    for f in range(N_FOLDS):
        cross.update(auto_positions(f"crossfit_fold{f}"))
    cross.update(auto_positions("crossfit_validation"))
    for name, pos in (("realigned_crossfit", cross), ("realigned_insample", auto_positions("insample"))):
        train_model(name, {**m, "source": f"{name}: training and validation insertions at auto-aligned positions"}, pos)
    # The release retrained without its confidence model, at the recorded positions (the baseline
    # of the same code path; the release itself is also scored).
    train_model("recorded", {**m, "source": "release retrained without the confidence model"})


def r2_sums(name, model_dir, ds, index, test, lo, hi):
    from ephysatlas.alignment.histology import valid_channels
    from ephysatlas.alignment.models import ChannelModel

    out = HERE / "sums" / f"{name}.npz"
    if out.exists():
        return dict(np.load(out, allow_pickle=True))
    cm = ChannelModel(str(model_dir), VINTAGE)
    acc = {k: [] for k in ("n", "s1", "s2", "res")}
    for pid in test:
        i = index[pid]
        ok = valid_channels(ds.features[i])
        y = np.clip(ds.features[i][ok], lo, hi)
        yhat = cm.predict(ds.human_xyz[i][ok], pid)
        acc["n"].append(len(y))
        acc["s1"].append(y.sum(0))
        acc["s2"].append((y**2).sum(0))
        acc["res"].append(((y - yhat) ** 2).sum(0))
    out.parent.mkdir(exist_ok=True)
    d = {k: np.array(v) for k, v in acc.items()} | {"pids": np.array(test)}
    np.savez(out, **d)
    return d


def mean_r2(s, w):
    n = (s["n"] * w).sum()
    s1, s2, res = ((s[k] * w[:, None]).sum(0) for k in ("s1", "s2", "res"))
    return float(np.mean(1 - res / (s2 - s1**2 / n)))


def stage_score(split):
    from scipy.stats import wilcoxon

    from ephysatlas.alignment.data import ChannelDataset
    from ephysatlas.alignment.models import ChannelModel

    test = split["test_pids"]
    ds = ChannelDataset.load(VINTAGE, exclude_pids=[])
    index = {str(p): i for i, p in enumerate(ds.pids)}
    stats = ChannelModel(str(RELEASE), VINTAGE).encoder.preprocessing_stats()
    lo, hi = (np.asarray(stats[k], float) for k in ("rec_ephys_low_pctl", "rec_ephys_high_pctl"))
    models = {"release": RELEASE, "recorded": HERE / "recorded" / REL,
              "realigned_crossfit": HERE / "realigned_crossfit" / REL,
              "realigned_insample": HERE / "realigned_insample" / REL}
    sums = {n: r2_sums(n, p, ds, index, test, lo, hi) for n, p in models.items()}
    rng = np.random.default_rng(0)
    rows = []
    for name, s in sums.items():
        row = dict(model=name, r2=mean_r2(s, np.ones(len(test))))
        if name != "release":
            boots = []
            for _ in range(2000):
                w = np.bincount(rng.integers(0, len(test), len(test)), minlength=len(test)).astype(float)
                boots.append(mean_r2(s, w) - mean_r2(sums["release"], w) + rng.normal(0, 0.0025 * np.sqrt(2)))
            row.update(delta=row["r2"] - mean_r2(sums["release"], np.ones(len(test))),
                       lo=float(np.percentile(boots, 2.5)), hi=float(np.percentile(boots, 97.5)))
        rows.append(row)
    r2 = pd.DataFrame(rows)
    r2.to_csv(HERE / "r2_realign.csv", index=False)
    print(r2.round(4).to_string(index=False))
    al = pd.concat([align(f"test_{n}", p, test).assign(model=n) for n, p in models.items()], ignore_index=True)
    al = al[al["error"].isna()]
    al.to_csv(HERE / "alignment_realign.csv", index=False)
    wide = {c: al.pivot(index="pid", columns="model", values=c) for c in ("cosmos_acc", "beryl_acc", "mean_distance_um")}
    out = []
    for name in models:
        r = dict(model=name, n=int(wide["mean_distance_um"][name].notna().sum()))
        for c, w in wide.items():
            r[f"median_{c}"] = float(w[name].median())
            if name != "release":
                pair = w[["release", name]].dropna()
                r[f"p_{c}"] = float(wilcoxon(pair["release"], pair[name]).pvalue)
        out.append(r)
    out = pd.DataFrame(out)
    out.to_csv(HERE / "alignment_realign_summary.csv", index=False)
    print(out.round(4).to_string(index=False))
    moved = {}
    for name in ("insample", "crossfit"):
        files = ([HERE / "alignment" / "insample" / "alignment_metrics.csv"] if name == "insample" else
                 [HERE / "alignment" / f"crossfit_fold{f}" / "alignment_metrics.csv" for f in range(N_FOLDS)]
                 + [HERE / "alignment" / "crossfit_validation" / "alignment_metrics.csv"])
        m = pd.concat([pd.read_csv(f) for f in files])
        moved[name] = dict(n=len(m), median_um=float(m["mean_distance_um"].median()),
                           over_500um=int((m["mean_distance_um"] > 500).sum()))
    (HERE / "realignment_moves.json").write_text(json.dumps(moved, indent=1))
    print(moved)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--stages", nargs="+", default=["folds", "align", "retrain", "score"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    split = load_split()
    for st in args.stages:
        {"folds": stage_folds, "align": stage_align, "retrain": stage_retrain, "score": stage_score}[st](split)


if __name__ == "__main__":
    main()
