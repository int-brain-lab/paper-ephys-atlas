"""The mice of the release (STAR Methods, "Mice"): counts, sex, age, strain and source, and whether
sex affects the held-out results.

- Cohort: every insertion of the channel- and unit-level splits and every insertion with prepared
  units, joined to its session and mouse on Alyx (read-only; cached in ``CACHE``).
- Sex: per held-out mouse, the mean unit negative log-likelihood under the unit-level model and the
  mean histology-based alignment scores (ibleatools scripts/run_alignment_heldout.py), as
  differences of medians (female minus male) with 95% bootstrap intervals over mice; the
  laboratory-adjusted versions remove each laboratory's mean first.

Settings at the top; a few minutes the first time (Alyx), seconds afterwards.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR

# --- user-editable settings ---------------------------------------------------------------------
TAG = "1.0.0"  # model version (Hub tag)
SPLIT_TAG = "0.0.1"  # the splits the 1.0.0 models were trained on
SPLITS = RESULTS_DIR / "releases" / "splits"  # split_<TAG>.json, split_<TAG>_unit.json (make_release_split.py)
UNIT_PREPARED = DATA_DIR / "unit_level_model_data" / f"prepared_data_{TAG}"
HELDOUT = RESULTS_DIR / "alignment" / f"heldout_{TAG}" / "alignment_metrics.csv"
CACHE = DATA_DIR / "alignment" / "insertion_mice.pqt"  # pid -> session, mouse (Alyx)
OUT = RESULTS_DIR / "paper_numbers" / f"mouse_cohort_{TAG}.csv"
ALYX = "https://alyx.internationalbrainlab.org"
N_BOOT = 10_000
# -------------------------------------------------------------------------------------------------


def insertions_of_release():
    """``({set: pids}, all pids)``: the insertions of the channel- and unit-level splits."""
    ch = json.loads((SPLITS / f"split_{SPLIT_TAG}.json").read_text())
    un = json.loads((SPLITS / f"split_{SPLIT_TAG}_unit.json").read_text())
    sets = {k: set(ch[f"{k}_pids"]) | set(un[f"{k}_pids"]) for k in ("train", "validation", "test")}
    units = set(map(str, np.unique(np.load(UNIT_PREPARED / "pids.npy", allow_pickle=True))))
    return sets, set().union(*sets.values()) | units


def mice_table(pids):
    """``[pid, eid, subject, date, lab, sex, birth_date, strain, line, source]``, from Alyx."""
    from one.api import ONE

    cached = pd.read_parquet(CACHE) if CACHE.exists() else pd.DataFrame(columns=["pid"])
    missing = sorted(set(pids) - set(cached["pid"]))
    if missing:
        one = ONE(base_url=ALYX, silent=True)

        def insertion(pid):
            r = one.alyx.rest("insertions", "list", id=pid, no_cache=True)
            i = (r[0].get("session_info") or {}) if r else {}
            return dict(pid=pid, eid=str(r[0]["session"]) if r else None, subject=i.get("subject"),
                        date=(i.get("start_time") or "")[:10], lab=i.get("lab"))

        def subject(name):
            r = [x for x in one.alyx.rest("subjects", "list", nickname=name, no_cache=True) if x.get("nickname") == name]
            x = r[0] if r else {}
            return dict(subject=name, **{k: x.get(k) for k in ("sex", "birth_date", "strain", "line", "source")})

        with ThreadPoolExecutor(4) as pool:
            new = pd.DataFrame(list(pool.map(insertion, missing)))
            mice = pd.DataFrame(list(pool.map(subject, sorted(new["subject"].dropna().unique()))))
        cached = pd.concat([cached, new.merge(mice, on="subject", how="left")], ignore_index=True)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        cached.to_parquet(CACHE)
    return cached[cached["pid"].isin(pids)].reset_index(drop=True)


def report(name, per_mouse, rng):
    """Female minus male difference of the medians of ``per_mouse.v``, with a bootstrap interval."""
    f = per_mouse.loc[per_mouse.sex == "F", "v"].to_numpy()
    m = per_mouse.loc[per_mouse.sex == "M", "v"].to_numpy()
    boots = [np.median(rng.choice(f, len(f))) - np.median(rng.choice(m, len(m))) for _ in range(N_BOOT)]
    print(f"{name}: F {np.median(f):.3f} (n={len(f)}), M {np.median(m):.3f} (n={len(m)}), difference "
          f"{np.median(f) - np.median(m):+.3f} [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]")


def main():
    sets, pids = insertions_of_release()
    t = mice_table(pids)
    t["age_weeks"] = (pd.to_datetime(t["date"], errors="coerce")
                      - pd.to_datetime(t["birth_date"], errors="coerce")).dt.days / 7
    t.to_csv(OUT, index=False)
    m = t.drop_duplicates("subject")
    print(f"insertions {len(t)}, mice {m['subject'].nunique()} {m['sex'].value_counts().to_dict()}, "
          f"laboratories {t['lab'].nunique()}")
    print("age at recording (weeks): min / median / max", *np.round(t["age_weeks"].quantile([0, 0.5, 1]), 1))
    for col in ("strain", "source", "line"):
        print(col, m[col].fillna("none").value_counts().to_dict())
    test = t[t["pid"].isin(sets["test"])].drop_duplicates("subject")
    print("test mice", len(test), test["sex"].value_counts().to_dict())

    # Sex against the held-out unit likelihood and alignment, per mouse
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent / "figures"))
    import _release

    rng = np.random.default_rng(0)
    bundle = _release.unit_release()
    data = bundle.data
    idx = np.flatnonzero(data.split == 2)
    lp = bundle.mixture.log_prob(bundle.z_scaled[idx], bundle.context_model.weights(idx))
    who = t.set_index("pid")[["subject", "sex", "lab"]]
    units = pd.DataFrame({"pid": np.asarray(data.pids)[idx].astype(str), "v": -lp}).join(who, on="pid")
    per_mouse = units.dropna(subset=["sex"]).groupby(["subject", "sex", "lab"], as_index=False)["v"].mean()
    report("unit NLL", per_mouse, rng)
    report("unit NLL, laboratory-adjusted", per_mouse.assign(v=per_mouse.v - per_mouse.groupby("lab").v.transform("mean")), rng)
    al = pd.read_csv(HELDOUT)
    al = al[(al["method"] == "histology") & al["error"].isna()].join(who, on="pid").dropna(subset=["sex"])
    for col in ("cosmos_acc", "beryl_acc", "median_distance_um"):
        per_mouse = al.groupby(["subject", "sex", "lab"], as_index=False)[col].mean().rename(columns={col: "v"})
        report(col, per_mouse, rng)
        report(f"{col}, laboratory-adjusted", per_mouse.assign(v=per_mouse.v - per_mouse.groupby("lab").v.transform("mean")), rng)


if __name__ == "__main__":
    main()
