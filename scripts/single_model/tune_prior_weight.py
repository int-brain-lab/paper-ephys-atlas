"""The single model's one free knob, tuned on VALIDATION: the likelihood temperature T.

On the histology trace (offset + uniform stretch grid of ``run_single_model.py``), the full
ephys-only score is ``S_T = sum_b (t_b + outside_b) / T + Pi_plan``, i.e. argmin of
``lik + T * Pi_plan``: T = 0 is variant A (likelihood only), T = the free-search temperature (of the release's fit)
(variant A+prior), T = inf the plan prior alone. T is chosen on the 90 VALIDATION insertions with
the criterion used for the ephys-only temperature (lowest median over the probes of the per-probe
median channel distance to the human alignment), then applied once to the TEST insertions.

Usage::

    python tune_prior_weight.py --split validation      # per-T metrics, chooses T
    python tune_prior_weight.py --split test             # per-T metrics (curve; not for selection)
                                                         # + the validation-chosen T with confidence

Writes ``prior_weight_<split>.csv`` (one row per pid and T) and, for test, rows of method
``single_A_prior_Tval`` appended to ``single_model_tuned_metrics.csv``.
"""

import argparse
import json
import time

import numpy as np
import pandas as pd

from run_single_model import (
    HERE,
    RELEASE_DIR,
    VINTAGE,
    ArcTrace,
    TraceLikelihood,
    ZeroPrior,
    best_of,
    place_rows,
    score_table,
)

T_GRID = (0.0, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0, np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=("validation", "test"), required=True)
    args = ap.parse_args()

    from iblatlas.atlas import AllenAtlas

    from ephysatlas.alignment.data import ChannelDataset, HistologyTraces, split_pids
    from ephysatlas.alignment.ephys_only import (
        EphysOnlyLocalizer,
        ProbeScore,
        check_planned_trajectory,
    )
    from ephysatlas.alignment.metrics import alignment_metrics
    from ephysatlas.alignment.models import ChannelModel

    cm = ChannelModel(str(RELEASE_DIR), VINTAGE)
    atlas = AllenAtlas()
    ds = ChannelDataset.load(VINTAGE)
    localizer = EphysOnlyLocalizer(cm, atlas)
    traces = HistologyTraces()
    pids = split_pids(cm, args.split)
    chosen_path = HERE / "prior_weight_chosen.json"
    T_chosen = None
    if args.split == "test":
        T_chosen = float(json.loads(chosen_path.read_text())["T"])
        print(f"[tune] applying the validation-chosen T = {T_chosen} to the test set")

    rows, tuned = [], []
    for i, pid in enumerate(pids, 1):
        probe = ds.probe(pid)
        rec = np.asarray(probe["features"], dtype=np.float64)
        trace = traces.trace(pid, atlas)
        if trace is None:
            rows.append(dict(pid=pid, error="no histology picks"))
            continue
        try:
            check_planned_trajectory(probe["planned_xyz"], localizer.score_cfg.min_usable_plan_span_um)
        except Exception as exc:  # noqa: BLE001
            rows.append(dict(pid=pid, error=repr(exc)))
            continue
        t0 = time.time()
        arc = ArcTrace(trace)
        prep = localizer._prepare(rec, pid)
        score = ProbeScore(localizer.grid, prep["wg"], prep["wx"], float(localizer.params["nu"]),
                           1.0, ZeroPrior(), None, localizer.score_cfg)
        tl = TraceLikelihood(score, arc)
        ref = localizer.prior.reference(np.asarray(probe["planned_xyz"], np.float64), prep["bins"])
        s0, lik, pri = score_table(tl, prep["bins"].centers_um, len(rec), clip=False,
                                   prior=localizer.prior, prior_ref=ref)
        t_tables = time.time() - t0
        for T in T_GRID:
            if T == 0:
                total = lik
            elif np.isinf(T):
                total = np.where(np.isfinite(lik), pri, np.inf)
            else:
                total = lik + T * pri  # same argmin as lik / T + prior
            b_s0, b_lam, _ = best_of(total, s0)
            xyz = place_rows(arc, b_s0, b_lam, len(rec), clip=False)
            m = alignment_metrics(probe["human_xyz"], xyz, atlas, valid=prep["valid"])
            rows.append(dict(pid=pid, T=T, s0_um=b_s0, stretch=b_lam, error="", **m))
            if T_chosen is not None and np.isclose(T, T_chosen):
                t1 = time.time()
                pred = cm.predict_std(xyz, pid)
                p_good = cm.confidence(rec, xyz, pred)
                p_good[~prep["valid"]] = np.nan
                row = dict(pid=pid, split="test", trace="picks", model_commit=cm.model_commit,
                           method="single_A_prior_Tval", temperature_T=T, s0_um=b_s0, stretch=b_lam)
                row.update(alignment_metrics(probe["human_xyz"], xyz, atlas, p_good=p_good,
                                             valid=prep["valid"]))
                row["seconds_search"] = t_tables
                row["seconds_confidence"] = time.time() - t1
                row["error"] = ""
                tuned.append(row)
        print(f"[tune] {args.split} {i}/{len(pids)} {pid[:8]} ({t_tables:.1f} s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(HERE / f"prior_weight_{args.split}.csv", index=False)
    okd = df[df["error"] == ""]
    curve = okd.groupby("T")[["median_distance_um", "cosmos_acc", "beryl_acc"]].median()
    curve["n"] = okd.groupby("T").size()
    print(curve.round(3).to_string())
    if args.split == "validation":
        best_T = float(okd.groupby("T")["median_distance_um"].median().idxmin())
        chosen_path.write_text(json.dumps(dict(
            T=best_T, criterion="lowest median over validation probes of the per-probe median channel distance",
            n_validation=int(okd.pid.nunique()),
            curve=okd.groupby("T")["median_distance_um"].median().rename(str).to_dict(),
        ), indent=2))
        print(f"[tune] chosen T = {best_T}")
    else:
        pd.DataFrame(tuned).to_csv(HERE / "single_model_tuned_metrics.csv", index=False)


if __name__ == "__main__":
    main()
