"""One model for both probe-localization settings (with / without histology): STAR Methods,
"One model for both settings".

The ephys-only localizer's likelihood (30 LF+AP features, 100 um depth bins, whitened Student-t
residuals against the 200 um lattice predictions, outside-lattice penalty; ``EphysOnlyLocalizer``
with the fitted parameters of the TAG release) is reused unchanged, but the probe is
constrained to the reconstructed histology trace (the same trace the histology DTW method uses:
the IBL histology track, ``HistologyTraces.trace``). No planned-trajectory prior.

Variants (per held-out test insertion of the TAG channel-model split):

- ``single_A``  hard trace constraint, rigid offset + uniform stretch: channel row r (depth 10 r um
  below the top channel) sits at arc length s0 + lam * 10 r along the trace (linearly
  extrapolated beyond its ends); bins at s0 + lam * c_b. Exhaustive grid: s0 every 10 um,
  lam in [0.80, 1.30] every 0.01 (1st-99th percentile of the human-alignment stretch on TRAIN
  probes); score = sum_b t_b + outside_b (the ephys-only likelihood; T is irrelevant without a
  prior). By-products from the same score table: ``single_A_narrow`` (lam in [0.85, 1.15]),
  ``single_A_rigid`` (lam = 1).
- ``single_A_prior`` the literal single model: A's grid with the full ephys-only score
  S = sum_b (t_b + outside_b) / T + Pi_plan (fitted plan prior and temperature T of the release's fit), i.e. the
  ephys-only posterior with the trajectory restricted to the histology trace (the prior then acts
  mainly on depth along the trace and stretch). Needs a usable planned trajectory.
- ``single_A_clip`` as A but positions clipped to the extended trace (no extrapolation beyond the
  brain boundary, the DTW convention) -- isolates the end handling.
- ``single_B``  the histology method's DTW (same function, open ends, 0.5 / 0.1 x median step
  penalties, rigid fallback below 90% coverage, same channel map) on a Student-t cost: valid
  channel i at trace sample j costs (t_b(j) + outside_b(j)) / n_b, b the depth bin of channel i
  (n_b its channels); channels in no bin cost 0. Isolates the likelihood (B vs histology) from the
  warping (A vs B).
- ``sqe_uniform`` (2x2 completion) the histology method's own squared-Euclidean 43-feature channel
  cost (read from its saved result) with A's offset + uniform stretch instead of DTW (positions
  clipped to the trace, as DTW).

Writes ``single_model_metrics.csv`` (one row per pid and variant, the same score columns as the
held-out runner, via ``ephysatlas.alignment.metrics.alignment_metrics``) and per-variant results
under ``results/<variant>/<pid>.npz``. Resumable.

Usage::

    python run_single_model.py [--limit N] [--overwrite]
    python tune_prior_weight.py --split validation
    python tune_prior_weight.py --split test
    python analyze.py
"""

from __future__ import annotations

import argparse
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from ephys_atlas.paths import RESULTS_DIR

TAG = "0.0.1"  # Hub tag (version) of the channel-level model
VINTAGE = "2026_W42"  # its feature release
RELEASE_DIR = RESULTS_DIR / "releases" / "ea-encoder-channel" / f"{TAG}_encoder"
HELDOUT_DIR = RESULTS_DIR / "alignment" / f"heldout_{TAG}"  # ibleatools scripts/run_alignment_heldout.py
HERE = RESULTS_DIR / "alignment" / f"single_model_{TAG}"  # outputs
HERE.mkdir(parents=True, exist_ok=True)

LAMBDAS = np.round(np.arange(0.80, 1.30 + 1e-9, 0.01), 2)
NARROW = (0.85, 1.15)
S0_STEP_UM = 10.0
PAD_TOP_UM = 4000.0  # extrapolation above the top end of the trace
PAD_BOTTOM_UM = 1000.0  # and below the ventral end
CHANNEL_SPACING_UM = 10.0  # row pitch, as the ephys-only depth bins

VARIANTS = (
    "single_A",
    "single_A_prior",
    "single_A_narrow",
    "single_A_rigid",
    "single_A_clip",
    "single_B",
    "sqe_uniform",
)
WITH_CONFIDENCE = ("single_A", "single_A_prior", "single_B", "sqe_uniform")


# -------------------------------------------------------------------------------------------
# Trace geometry: arc-length parameterisation with linear extrapolation beyond both ends
# -------------------------------------------------------------------------------------------


class ArcTrace:
    """A trace (m, top first) as a function of arc length (um, 0 at its top sample)."""

    def __init__(self, trace_m: np.ndarray, n_edge: int = 100):
        xyz = np.asarray(trace_m, dtype=np.float64) * 1e6
        seg = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
        keep = np.r_[True, seg > 1e-9]
        xyz = xyz[keep]
        self.xyz = xyz
        self.s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))]
        self.length = float(self.s[-1])
        k = int(min(n_edge, len(xyz) - 1))
        d_top = xyz[0] - xyz[k]
        d_bot = xyz[-1] - xyz[-1 - k]
        self.d_top = d_top / np.linalg.norm(d_top)
        self.d_bot = d_bot / np.linalg.norm(d_bot)

    def __call__(self, arc_um: np.ndarray, clip: bool = False) -> np.ndarray:
        """``[..., 3]`` positions (um) at ``arc_um``; beyond the ends extrapolated (or clipped)."""
        a = np.asarray(arc_um, dtype=np.float64)
        flat = a.reshape(-1)
        ac = np.clip(flat, 0.0, self.length)
        out = np.column_stack([np.interp(ac, self.s, self.xyz[:, d]) for d in range(3)])
        if not clip:
            top, bot = flat < 0.0, flat > self.length
            out[top] = self.xyz[0] + (-flat[top])[:, None] * self.d_top
            out[bot] = self.xyz[-1] + (flat[bot] - self.length)[:, None] * self.d_bot
        return out.reshape(a.shape + (3,))


def mirror_left_um(xyz_um: np.ndarray) -> np.ndarray:
    """Positions (um) folded onto the left hemisphere about the atlas midline, as the models."""
    from ephysatlas.alignment.ephys_only import mirror_left

    return mirror_left(np.asarray(xyz_um, dtype=np.float64), unit=1e6)


class ZeroPrior:
    """No prior: the trace replaces the planned-trajectory prior."""

    def evaluate(self, traces_um, ref):  # noqa: ARG002
        return np.zeros(len(traces_um))


# -------------------------------------------------------------------------------------------
# Variant A: offset + uniform stretch on the trace, exhaustive grid, ephys-only likelihood
# -------------------------------------------------------------------------------------------


ARC_STEP_UM = 1.0  # the trace is sampled every 1 um; bin positions snap to the nearest sample


class TraceLikelihood:
    """The ephys-only per-bin likelihood terms at every 1 um sample of the (extended) trace.

    ``cost[b, k] = t_b(p_k) + lambda_out * outside(p_k)`` with exactly the ephys-only terms
    (``ProbeScore.components``: trilinear lattice interpolation of the whitened predictions,
    whitened Student-t, outside-lattice penalty); bin positions are snapped to the nearest 1 um
    sample (<= 0.5 um from the exact point, against a 200 um lattice).
    """

    def __init__(self, score, arc: ArcTrace, chunk: int = 4000):
        self.arc = arc
        self.a0 = -PAD_TOP_UM
        self.grid_arc = np.arange(self.a0, arc.length + PAD_BOTTOM_UM + ARC_STEP_UM, ARC_STEP_UM)
        self.xyz_um = arc(self.grid_arc)  # own hemisphere
        left = mirror_left_um(self.xyz_um)
        B = score.wx.shape[0]
        cost = np.empty((B, len(left)))
        for i in range(0, len(left), chunk):
            # components() of N one-point "trajectories" per bin: evaluate bin by bin via the
            # same arithmetic as ProbeScore.components (lik + outside), vectorised over samples.
            pts = left[i : i + chunk]
            ids, w, d_nn = score.grid.locate(pts)
            from ephysatlas.alignment.ephys_only import DenseGrid, outside_penalty

            pw = DenseGrid.interp(score.wg, ids, w)  # [n, F]
            e = score.wx[:, None, :] - pw[None, :, :]  # [B, n, F]
            m = (e * e).sum(axis=2)
            lik = 0.5 * (score.nu + score.wx.shape[1]) * np.log1p(m / (score.nu - 2.0))
            out = score.cfg.lambda_out * outside_penalty(d_nn, score.cfg)
            cost[:, i : i + chunk] = lik + out[None, :]
        self.cost = cost
        # the clipped version: positions clipped to [0, L] (on the trace, the DTW convention)
        self.k_lo = int(round((0.0 - self.a0) / ARC_STEP_UM))
        self.k_hi = int(round((arc.length - self.a0) / ARC_STEP_UM))

    def index(self, arc_um, clip: bool):
        k = np.rint((np.asarray(arc_um) - self.a0) / ARC_STEP_UM).astype(np.int64)
        if clip:
            return np.clip(k, self.k_lo, self.k_hi)
        return np.clip(k, 0, self.cost.shape[1] - 1)


def score_table(tl: TraceLikelihood, centers_um, n_rows, clip: bool, prior=None, prior_ref=None, T=1.0):
    """``(s0 [n], table [n_lambda, n], prior_table)`` over the (s0, lam) grid.

    ``table`` = sum_b (t_b + outside_b) (the ephys-only likelihood without the 1/T); with ``prior``
    also the plan prior of each trajectory (``prior_table``, else None). s0 (arc of row 0) ranges
    so that every channel row lies within [-PAD_TOP, L + PAD_BOTTOM]; other cells are inf.
    """
    span = (n_rows - 1) * CHANNEL_SPACING_UM
    L = tl.arc.length
    s0 = np.arange(-PAD_TOP_UM, L + PAD_BOTTOM_UM + 0.5 * S0_STEP_UM, S0_STEP_UM)
    table = np.full((len(LAMBDAS), len(s0)), np.inf)
    ptable = None if prior is None else np.full_like(table, np.inf)
    c = np.asarray(centers_um, dtype=np.float64)
    bidx = np.arange(len(c))[None, :]
    for li, lam in enumerate(LAMBDAS):
        ok = s0 + lam * span <= L + PAD_BOTTOM_UM + 1e-6
        if not ok.any():
            continue
        k = tl.index(s0[ok, None] + lam * c[None, :], clip)  # [n_ok, B]
        table[li, ok] = tl.cost[bidx, k].sum(axis=1)
        if prior is not None:
            ptable[li, ok] = prior.evaluate(mirror_left_um(tl.xyz_um[k]), prior_ref)
    return s0, table, ptable


def best_of(table, s0, lam_mask=None):
    t = table.copy()
    if lam_mask is not None:
        t[~lam_mask] = np.inf
    li, si = np.unravel_index(int(np.argmin(t)), t.shape)
    return float(s0[si]), float(LAMBDAS[li]), float(t[li, si])


def place_rows(arc: ArcTrace, s0, lam, n_rows, clip):
    rows = np.arange(n_rows, dtype=np.float64) * CHANNEL_SPACING_UM
    return arc(s0 + lam * rows, clip=clip) * 1e-6  # m, the trace's own hemisphere


# -------------------------------------------------------------------------------------------
# Variant B: the histology DTW on a Student-t bin cost
# -------------------------------------------------------------------------------------------


def student_t_bin_cost(localizer, prep, trace_m):
    """``[B, L]`` t_b(p_j) + outside(p_j) at the trace samples (ephys-only likelihood terms)."""
    from ephysatlas.alignment.ephys_only import DenseGrid, outside_penalty

    pts = mirror_left_um(np.asarray(trace_m, dtype=np.float64) * 1e6)
    ids, w, d_nn = localizer.grid.locate(pts)
    pw = DenseGrid.interp(prep["wg"], ids, w)  # [L, F] whitened predictions
    wx = prep["wx"]
    m = (wx**2).sum(1)[:, None] + (pw**2).sum(1)[None, :] - 2.0 * wx @ pw.T
    nu = float(localizer.params["nu"])
    t = 0.5 * (nu + wx.shape[1]) * np.log1p(np.maximum(m, 0.0) / (nu - 2.0))
    out = localizer.score_cfg.lambda_out * outside_penalty(d_nn, localizer.score_cfg)
    return t + out[None, :]


def align_dtw_student_t(localizer, prep, trace_m, valid_h):
    from ephysatlas.alignment.histology import (
        DTW_HORIZONTAL_PENALTY,
        DTW_VERTICAL_PENALTY,
        MIN_OVERLAP_FRACTION,
        dynamic_time_warping,
        path_to_channel_map,
    )

    bin_cost = student_t_bin_cost(localizer, prep, trace_m)  # [B, L]
    n_rows = len(valid_h)
    bin_of = np.full(n_rows, -1)
    for b, rows in enumerate(prep["bins"].channel_idx):
        bin_of[rows] = b
    n_b = np.array([len(r) for r in prep["bins"].channel_idx], dtype=np.float64)
    vrows = np.flatnonzero(valid_h)
    c = np.zeros((len(vrows), bin_cost.shape[1]))
    has = bin_of[vrows] >= 0
    c[has] = bin_cost[bin_of[vrows][has]] / n_b[bin_of[vrows][has]][:, None]
    scale = float(np.median(c[np.isfinite(c)]))
    j_start, j_end, path, total = dynamic_time_warping(
        c,
        lam_d=0.0,
        lam_u=DTW_VERTICAL_PENALTY * scale,
        lam_l=DTW_HORIZONTAL_PENALTY * scale,
        open_begin=True,
    )
    rigid = (j_end - j_start + 1) < int(MIN_OVERLAP_FRACTION * len(vrows))
    if rigid:  # best constant shift of the cost (as rigid_assignment, on this cost)
        n, L = c.shape
        ii = np.arange(n)
        sums = np.array([c[ii, k + ii].sum() for k in range(0, L - n + 1)])
        # trace shorter than the probe: shift 0, the map clips (as rigid_assignment)
        k = int(np.argmin(sums)) if len(sums) else 0
        j_start, j_end, path = k, k + n - 1, [(i, k + i) for i in range(n)]
    ch2tr = path_to_channel_map(path, valid_h, len(trace_m))
    return np.asarray(trace_m, dtype=np.float64)[ch2tr], dict(
        j_start=int(j_start), j_end=int(j_end), rigid_fallback=bool(rigid),
        dtw_total_cost=float(total), cost_median=scale,
    )


# -------------------------------------------------------------------------------------------
# 2x2 completion: squared-Euclidean channel cost (histology's), offset + uniform stretch
# -------------------------------------------------------------------------------------------


def align_sqe_uniform(feature_cost, valid_h, trace_m):
    """Grid over (s0, lam) in trace samples (10 um); valid channel rows r at s0 + lam r, clipped to
    the trace; cost linearly interpolated along the trace; score = sum over valid channels."""
    c = np.asarray(feature_cost, dtype=np.float64)
    n, L = c.shape
    vrows = np.flatnonzero(valid_h).astype(np.float64)
    ii = np.arange(n)
    best = (np.inf, 0.0, 1.0)
    for lam in LAMBDAS:
        s0 = np.arange(-np.ceil(lam * vrows[-1]), L, 1.0)
        u = np.clip(s0[:, None] + lam * vrows[None, :], 0.0, L - 1.0)  # [n_s0, n]
        j0 = np.floor(u).astype(int)
        j1 = np.minimum(j0 + 1, L - 1)
        f = u - j0
        tot = ((1 - f) * c[ii[None, :], j0] + f * c[ii[None, :], j1]).sum(axis=1)
        k = int(np.argmin(tot))
        if tot[k] < best[0]:
            best = (float(tot[k]), float(s0[k]), float(lam))
    _, s0, lam = best
    rows = np.arange(len(valid_h), dtype=np.float64)
    j = np.clip(np.round(s0 + lam * rows).astype(int), 0, L - 1)
    return np.asarray(trace_m, dtype=np.float64)[j], dict(s0_samples=s0, stretch=lam)


# -------------------------------------------------------------------------------------------


def _done(csv_path):
    if not csv_path.exists():
        return set()
    df = pd.read_csv(csv_path)
    return set(zip(df["pid"].astype(str), df["method"].astype(str)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    args = ap.parse_args()

    from iblatlas.atlas import AllenAtlas

    from ephysatlas.alignment.data import ChannelDataset, HistologyTraces, split_pids
    from ephysatlas.alignment.ephys_only import (
        EphysOnlyLocalizer,
        ProbeScore,
        check_planned_trajectory,
    )
    from ephysatlas.alignment.histology import valid_channels
    from ephysatlas.alignment.metrics import alignment_metrics
    from ephysatlas.alignment.models import ChannelModel
    from ephysatlas.alignment.result import AlignmentResult

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "single_model_metrics.csv"
    done = set() if args.overwrite else _done(csv_path)

    t_load = time.time()
    cm = ChannelModel(str(RELEASE_DIR), VINTAGE)
    atlas = AllenAtlas()
    ds = ChannelDataset.load(VINTAGE)
    localizer = EphysOnlyLocalizer(cm, atlas)  # cached lattice predictions + fitted parameters
    traces = HistologyTraces()
    pids = split_pids(cm, "test")
    print(
        f"[single] model {cm.model_commit}, nu={float(localizer.params['nu'])}, "
        f"T={localizer.T}, {len(pids)} test pids, loaded in {time.time() - t_load:.0f} s",
        flush=True,
    )
    if args.limit:
        pids = pids[: args.limit]

    rows_out = []
    for i, pid in enumerate(pids, 1):
        todo = [v for v in VARIANTS if (pid, v) not in done]
        if not todo:
            continue
        probe = ds.probe(pid)
        rec = np.asarray(probe["features"], dtype=np.float64)
        human = probe["human_xyz"]
        n_rows = len(rec)
        base = dict(pid=pid, split="test", trace="picks", model_commit=cm.model_commit)
        trace = traces.trace(pid, atlas)
        if trace is None:
            for v in todo:
                rows_out.append(dict(base, method=v, error="no histology picks"))
            continue
        arc = ArcTrace(trace)
        valid_h = valid_channels(rec)
        res = {}  # variant -> (channel_xyz m, valid, diagnostics, seconds)

        # --- variant A (+ narrow / rigid by-products) and A_clip -----------------------------
        try:
            t0 = time.time()
            prep = localizer._prepare(rec, pid)  # bins, whitened bin means, lattice
            score = ProbeScore(
                localizer.grid, prep["wg"], prep["wx"], float(localizer.params["nu"]),
                1.0, ZeroPrior(), None, localizer.score_cfg,
            )
            centers = prep["bins"].centers_um
            tl = TraceLikelihood(score, arc)
            t_prep = time.time() - t0
            t1 = time.time()
            s0, table, _ = score_table(tl, centers, n_rows, clip=False)
            for name, mask in (
                ("single_A", None),
                ("single_A_narrow", (LAMBDAS >= NARROW[0] - 1e-9) & (LAMBDAS <= NARROW[1] + 1e-9)),
                ("single_A_rigid", np.isclose(LAMBDAS, 1.0)),
            ):
                b_s0, b_lam, b_sc = best_of(table, s0, mask)
                xyz = place_rows(arc, b_s0, b_lam, n_rows, clip=False)
                res[name] = [
                    xyz, prep["valid"],
                    dict(s0_um=b_s0, stretch=b_lam, score=b_sc, n_bins=len(centers),
                         trace_length_um=arc.length),
                    None,
                ]
            t_a = t_prep + time.time() - t1  # one score table serves the three
            for name in ("single_A", "single_A_narrow", "single_A_rigid"):
                res[name][3] = t_a
            # exactness check: the unsnapped ephys-only likelihood at A's optimum
            d = res["single_A"][2]
            exact = score.components(
                mirror_left_um(arc(d["s0_um"] + d["stretch"] * centers.astype(np.float64)))[None]
            )
            d["score_exact"] = float(exact["lik_sum"][0] + exact["outside"][0])
            t1 = time.time()
            s0c, table_c, _ = score_table(tl, centers, n_rows, clip=True)
            b_s0, b_lam, b_sc = best_of(table_c, s0c)
            res["single_A_clip"] = (
                place_rows(arc, b_s0, b_lam, n_rows, clip=True), prep["valid"],
                dict(s0_um=b_s0, stretch=b_lam, score=b_sc), t_prep + time.time() - t1,
            )
            # --- A + the ephys-only plan prior at the fitted temperature: the literal single
            # model (same prior and likelihood as ephys-only, trajectory restricted to the trace)
            try:
                t1 = time.time()
                check_planned_trajectory(probe["planned_xyz"], localizer.score_cfg.min_usable_plan_span_um)
                ref = localizer.prior.reference(np.asarray(probe["planned_xyz"], np.float64), prep["bins"])
                s0p, table_p, ptable = score_table(
                    tl, centers, n_rows, clip=False, prior=localizer.prior, prior_ref=ref
                )
                post = table_p / localizer.T + ptable
                b_s0, b_lam, b_sc = best_of(post, s0p)
                li = int(np.argmin(np.abs(LAMBDAS - b_lam)))
                si = int(np.argmin(np.abs(s0p - b_s0)))
                res["single_A_prior"] = (
                    place_rows(arc, b_s0, b_lam, n_rows, clip=False), prep["valid"],
                    dict(s0_um=b_s0, stretch=b_lam, score=b_sc, prior=float(ptable[li, si]),
                         likelihood_over_T=float(table_p[li, si] / localizer.T),
                         temperature_T=float(localizer.T)),
                    t_prep + time.time() - t1,
                )
            except Exception as exc:  # noqa: BLE001 - e.g. placeholder plan
                res["single_A_prior"] = repr(exc)
            # --- variant B: DTW on the Student-t bin cost (same preparation as A) --------------
            t2 = time.time()
            xyz_b, diag_b = align_dtw_student_t(localizer, prep, trace, valid_h)
            res["single_B"] = (xyz_b, valid_h, diag_b, t_prep + time.time() - t2)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            for v in ("single_A", "single_A_prior", "single_A_narrow", "single_A_rigid", "single_A_clip", "single_B"):
                res.setdefault(v, repr(exc))

        # --- sqe_uniform: the histology cost, offset + uniform stretch ------------------------
        try:
            t3 = time.time()
            with np.load(HELDOUT_DIR / "results" / "histology" / f"{pid}.npz") as f:
                fc = f["diag_feature_cost"] if "diag_feature_cost" in f.files else f["cost_matrix"]
                tr_saved = f["trace_xyz"]
            if tr_saved.shape != trace.shape or np.abs(tr_saved - trace).max() > 1e-9:
                raise RuntimeError("saved histology trace differs from HistologyTraces")
            xyz_c, diag_c = align_sqe_uniform(fc, valid_h, trace)
            res["sqe_uniform"] = (xyz_c, valid_h, diag_c, time.time() - t3)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            res["sqe_uniform"] = repr(exc)

        msg = []
        for v in todo:
            row = dict(base, method=v)
            r = res.get(v)
            if isinstance(r, str) or r is None:
                row["error"] = r or "not run"
                rows_out.append(row)
                continue
            xyz, valid, diag, secs = r
            t4 = time.time()
            p_good = None
            if v in WITH_CONFIDENCE:
                pred_std = cm.predict_std(xyz, pid)
                p_good = cm.confidence(rec, xyz, pred_std)
                p_good[~np.asarray(valid, bool)] = np.nan
                AlignmentResult(
                    method=v, pid=pid, channel_xyz=xyz, recorded=rec, predicted_std=pred_std,
                    recorded_std=cm.standardize(rec), p_good=p_good, valid=np.asarray(valid, bool),
                    trace_xyz=trace, feature_names=list(cm.features),
                    diagnostics={k: val for k, val in diag.items()},
                ).save(out_dir / "results" / v / f"{pid}.npz")
            t_conf = time.time() - t4
            row.update(alignment_metrics(human, xyz, atlas, p_good=p_good, valid=valid))
            row.update(diag)
            row["seconds_search"] = float(secs)
            row["seconds_confidence"] = float(t_conf) if v in WITH_CONFIDENCE else np.nan
            row["error"] = ""
            rows_out.append(row)
            msg.append(f"{v}={row['cosmos_acc']:.2f}/{row['beryl_acc']:.2f}/{row['mean_distance_um']:.0f}")
        print(f"[single] {i}/{len(pids)} {pid[:8]}: " + " ".join(msg), flush=True)
        if len(rows_out) >= 30:
            _flush(csv_path, rows_out)
            rows_out = []
    _flush(csv_path, rows_out)
    print(f"[single] done -> {csv_path}")


def _flush(csv_path, rows):
    if not rows:
        return
    new = pd.DataFrame(rows)
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        keys = set(zip(new["pid"].astype(str), new["method"].astype(str)))
        old = old[[(p, m) not in keys for p, m in zip(old["pid"].astype(str), old["method"].astype(str))]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(csv_path, index=False)


if __name__ == "__main__":
    main()
