"""Score the per-level retrainings (train_levels.py) on the test insertions of the automatic split.

- R2: predictions at the recorded channel positions (the insertion's own channels are never
  neighbours) against the recorded features, clipped to the released model's training percentiles
  for every model alike. Per model and test insertion the sums n, sum y, sum y^2 and
  sum (y - yhat)^2 are kept (``sums/<model>.npz``), so R2 can be computed on any subset and
  bootstrapped over insertions (paired between models).
- Histology auto-alignment of every test insertion with every model (``ephysatlas.alignment``
  runner), scored against the recorded positions.

- The variability of the mean R2 between trainings, from SEED_MODELS retrained with SEEDS
  (``python train_levels.py --models none L3 --seed 1``, then 2 and 3).

Reports (in this folder): r2_levels.csv (mean R2 per model on: the test insertions that pass
every level, the test insertions that pass the model's level, all 210), r2_posthoc.csv (the
unfiltered model on test insertions that pass vs fail each level), seed_sd.json,
alignment_levels.csv.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR
from train_levels import HERE, MODEL_TAG, QC_TABLE, manifests  # noqa: E402

VINTAGE = "2026_W50"
# The clipping percentiles of the targets, the same for every model: those of the released model.
PUBLISHED = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{MODEL_TAG}_encoder"
REL = Path("releases") / "ea-encoder-channel" / f"{MODEL_TAG}_encoder"
LEVELS = ("L1", "L2", "L3", "L4", "L5")
MODELS = {m: HERE / f"{m}_s0" / REL for m in ("none",) + LEVELS}
N_BOOT = 2000
SEED_MODELS, SEEDS = ("none", "L3"), (0, 1, 2, 3)  # repeated trainings, for the between-training SD


def r2_sums(name, path, ds, index, test, lo, hi):
    from ephysatlas.alignment.histology import valid_channels
    from ephysatlas.alignment.models import ChannelModel

    out = HERE / "sums" / f"{name}.npz"
    if out.exists():
        return dict(np.load(out, allow_pickle=True))
    cm = ChannelModel(str(path), VINTAGE)
    n, s1, s2, res = [], [], [], []
    for pid in test:
        i = index[pid]
        ok = valid_channels(ds.features[i])
        y = np.clip(ds.features[i][ok], lo, hi)
        yhat = cm.predict(ds.human_xyz[i][ok], pid)
        n.append(len(y))
        s1.append(y.sum(0))
        s2.append((y**2).sum(0))
        res.append(((y - yhat) ** 2).sum(0))
    out.parent.mkdir(exist_ok=True)
    d = dict(pids=np.array(test), n=np.array(n), s1=np.array(s1), s2=np.array(s2), res=np.array(res))
    np.savez(out, **d)
    print(f"[r2] {name} done", flush=True)
    return d


def mean_r2(s, mask):
    n = s["n"][mask].sum()
    s1, s2, res = (s[k][mask].sum(0) for k in ("s1", "s2", "res"))
    return float(np.mean(1 - res / (s2 - s1**2 / n)))


def boot_delta(a, b, mask, rng, seed_sd):
    """Mean R2 of a minus b on ``mask``, with a 95% interval: paired bootstrap over insertions
    combined with the training-to-training variability (SD ``seed_sd``) of both models."""
    idx = np.flatnonzero(mask)
    d0 = mean_r2(a, mask) - mean_r2(b, mask)
    boots = []
    for _ in range(N_BOOT):
        m = np.zeros(len(mask), bool)
        pick = rng.choice(idx, len(idx))
        w = np.bincount(pick, minlength=len(mask))
        sa = {k: (a[k] * w[:, None] if a[k].ndim > 1 else a[k] * w) for k in ("n", "s1", "s2", "res")}
        sb = {k: (b[k] * w[:, None] if b[k].ndim > 1 else b[k] * w) for k in ("n", "s1", "s2", "res")}
        m[:] = w > 0
        boots.append(mean_r2(sa, m) - mean_r2(sb, m) + rng.normal(0, seed_sd * np.sqrt(2)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return d0, float(lo), float(hi)


def alignments(name, path, test):
    from ephysatlas.alignment.runner import RunSettings, run_alignments

    # Every insertion, whatever the QC says of it.
    csv = run_alignments(test, RunSettings(out_dir=HERE / "alignment" / name, methods=("histology",), trace="picks",
                                           vintage=VINTAGE, channel_repo_id=str(path), exclude_pids=[]))
    m = pd.read_csv(csv)
    m["model"] = name
    return m


def main():
    from ephysatlas.alignment.data import ChannelDataset
    from ephysatlas.alignment.models import ChannelModel

    test = [str(p) for p in manifests()["none"]["test_pids"]]
    lab = pd.read_parquet(QC_TABLE).reindex(test)
    ds = ChannelDataset.load(VINTAGE, exclude_pids=[])
    index = {str(p): i for i, p in enumerate(ds.pids)}
    stats = ChannelModel(str(PUBLISHED), VINTAGE).encoder.preprocessing_stats()
    lo = np.asarray(stats["rec_ephys_low_pctl"], float)
    hi = np.asarray(stats["rec_ephys_high_pctl"], float)
    ready = {n: p for n, p in MODELS.items() if (p / "checksums.json").exists()}
    print("models:", list(ready), flush=True)
    sums = {n: r2_sums(n, p, ds, index, test, lo, hi) for n, p in ready.items()}

    rng = np.random.default_rng(0)
    common = ~lab[[f"{L}_bad" for L in LEVELS]].any(axis=1).to_numpy()
    # SD of the mean R2 between trainings: variance over SEEDS, pooled over SEED_MODELS
    var = []
    for m in SEED_MODELS:
        names = {sd: m if sd == 0 else f"{m}_s{sd}" for sd in SEEDS}
        seeds = {n: HERE / f"{m}_s{sd}" / REL for sd, n in names.items()}
        r2 = [mean_r2(r2_sums(n, p, ds, index, test, lo, hi), common) for n, p in seeds.items()]
        var.append(np.var(r2, ddof=1))
    seed_sd = float(np.sqrt(np.mean(var)))
    (HERE / "seed_sd.json").write_text(json.dumps(dict(seed_sd_mean_r2=seed_sd, models=SEED_MODELS, seeds=SEEDS)))
    print(f"between-training SD of the mean R2: {seed_sd:.4f}", flush=True)
    rows = []
    for name, s in sums.items():
        own = np.ones(len(test), bool) if name == "none" else ~lab[f"{name}_bad"].to_numpy()
        row = dict(model=name)
        row.update(r2_common=mean_r2(s, common), n_common=int(common.sum()),
                   r2_own=mean_r2(s, own), n_own=int(own.sum()), r2_all=mean_r2(s, np.ones(len(test), bool)))
        if name != "none" and "none" in sums:
            for subset, mask in (("common", common), ("own", own)):
                d, a, b = boot_delta(s, sums["none"], mask, rng, seed_sd)
                row.update({f"delta_{subset}": d, f"lo_{subset}": a, f"hi_{subset}": b})
        rows.append(row)
    man = json.loads((HERE / "manifests.json").read_text())
    r2 = pd.DataFrame(rows)
    r2["n_train"] = [man[m]["train_pids"] for m in r2["model"]]
    r2.to_csv(HERE / "r2_levels.csv", index=False)
    print(r2.round(4).to_string(index=False))

    if "none" in sums:  # post hoc: the unfiltered model on test insertions that pass vs fail
        post = []
        for L in LEVELS:
            bad = lab[f"{L}_bad"].to_numpy()
            post.append(dict(level=L, n_pass=int((~bad).sum()), n_fail=int(bad.sum()),
                             r2_pass=mean_r2(sums["none"], ~bad),
                             r2_fail=mean_r2(sums["none"], bad) if bad.sum() >= 3 else np.nan))
        post = pd.DataFrame(post)
        post.to_csv(HERE / "r2_posthoc.csv", index=False)
        print(post.round(4).to_string(index=False))

    al = pd.concat([alignments(n, p, test) for n, p in ready.items()], ignore_index=True)
    al.to_csv(HERE / "alignment_metrics.csv", index=False)
    al = al[al["error"].isna()].merge(lab[[f"{L}_bad" for L in LEVELS]], left_on="pid", right_index=True)
    al["common"] = ~al[[f"{L}_bad" for L in LEVELS]].any(axis=1)
    summ = (al[al["common"]].groupby("model")[["cosmos_acc", "beryl_acc", "median_distance_um"]].median()
            .reindex(list(ready)))
    summ.to_csv(HERE / "alignment_levels.csv")
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
