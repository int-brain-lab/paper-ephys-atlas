"""Shared pieces of the evaluation of the channel-level model (panel d of the channel interpolation
figure, the interpolation accuracy figure, the interpolation-methods table): data, neighbour draws as the release predicts,
spatial smoothers, R2 and the bootstrap over insertions.

The scripts of this folder answer how good the interpolation is: against spatial smoothing at every
kernel width (heldout.py), against the replicability of the recordings (heldout.py, the ceiling),
as a function of the sampling density around a channel (density.py), and over other train / test
splits (cv_folds.py, cv_summary.py). Outputs go to RESULTS_DIR/interpolation_evaluation/<release>.

Run them with ibleatools at or after the W45 release (``SpatialEncoder.prediction_options``) on the
path; this module adds scripts/figures (interpolation_ablation, _release) itself.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))

import interpolation_ablation as ablation  # noqa: E402
from _release import CHANNEL_MODEL_TAG, interpolation_evaluation_dir  # noqa: E402
from ephys_atlas.paths import DATA_DIR, RESULTS_DIR  # noqa: E402
from ephysatlas.models.encoder_inpainting import NEIGHBOUR_DRAW_SEED  # noqa: E402
from ephysatlas.spatial_encoder.utils import (  # noqa: E402
    FEATURE_GROUPS,
    FEATURE_LIST,
    ChannelNN,
)
from sklearn.neighbors import KDTree  # noqa: E402

# Everything these scripts write, and the figure scripts read.
EVAL_DIR = interpolation_evaluation_dir
GROUPS = ("lf", "ap", "waveform")
GROUP_INDEX = {g: np.array([FEATURE_LIST.index(f) for f in FEATURE_GROUPS[g]]) for g in GROUPS}
# Subject of every insertion (the QC's table) and session of every insertion.
MICE = RESULTS_DIR / "qc" / ablation.VINTAGE / "mice.csv"
SESSIONS = DATA_DIR / "alignment" / "insertion_sessions.pqt"
SPLIT = RESULTS_DIR / "releases" / "splits" / f"split_{CHANNEL_MODEL_TAG}.json"
RADIUS_UM = 500
M_MAX = 8
DRAWS = 4


def subject_of(pids) -> np.ndarray:
    mice = pd.read_csv(MICE).set_index("pid")["subject"]
    return pd.Series(np.asarray(pids, dtype=str)).map(mice).fillna("?").to_numpy()


def session_of(pids) -> np.ndarray:
    sessions = pd.read_parquet(SESSIONS).set_index("pid")["eid"]
    return pd.Series(np.asarray(pids, dtype=str)).map(sessions).to_numpy()


def release_split() -> dict:
    return json.loads(SPLIT.read_text())


def channel_arrays(loader, e_mean, e_std, ctx_manager, pid_names, trilinear=False):
    """``xyz`` (mirrored, m), ``y`` (feature units, clipped as in training), raw ``ctx`` and the
    ``pid`` of every recorded channel of a loader, in loader order."""
    sample = ctx_manager.sample_context_trilinear_m if trilinear else ctx_manager.sample_context_numpy_m
    xyzs, ys, ctxs, pids = [], [], [], []
    for batch in loader:
        _, p_q, _, _, _, has, y_std, pid = batch
        m = has.bool()
        xyz = p_q[m].cpu().numpy()
        y = y_std[m].cpu().numpy() * e_std[None] + e_mean[None]
        pack = sample(xyz, mode="clip")
        xyzs.append(xyz)
        ys.append(y)
        ctxs.append(np.concatenate([pack["cell_pc"], pack["gene_pc"]], axis=1))
        # The collate returns the probe index of each item as a tuple of scalar tensors.
        index = np.array([float(x) for x in pid]) if isinstance(pid, (tuple, list)) else pid.cpu().numpy()
        pids.append(np.asarray(pid_names)[index[m.cpu().numpy()].astype(int)])
    return np.concatenate(xyzs), np.concatenate(ys), np.concatenate(ctxs), np.concatenate(pids)


def standardise_context(ctx_raw, ctx_mean, ctx_std):
    """As ``SpatialEncoder._standardised_context``: all-zero context (outside the atlas) stays zero."""
    ctx = np.asarray(ctx_raw, np.float32).copy()
    valid = ctx.sum(axis=1) != 0
    ctx[valid] = (ctx[valid] - ctx_mean) / ctx_std
    return ctx


class Bank:
    """The training channels a prediction may read: positions (mirrored, m), standardised
    features and the insertion of each."""

    def __init__(self, xyz, feat_std, pid):
        self.xyz = np.asarray(xyz, np.float64)
        self.feat = np.asarray(feat_std, np.float32)
        self.pid = np.asarray(pid).astype(str)
        self.nn = ChannelNN(self.xyz)
        self.tree = KDTree(self.xyz)


def neighbour_pools(bank, xyz_m, banned=None, radius_um=RADIUS_UM, m_max=M_MAX):
    """For each query, the nearest ``8 * m_max`` bank channels within the radius, as
    ``SpatialEncoder._neighbour_draws`` gathers them (``-1`` pads). ``banned[i]`` is a set of
    insertions removed from the bank for query ``i`` (the density experiment)."""
    cap = 8 * m_max
    pool = np.full((len(xyz_m), cap), -1, dtype=np.int64)
    if banned is None:
        candidates = bank.nn.query_radius(np.asarray(xyz_m, np.float64), r_m=radius_um * 1e-6, k_cap=cap)
        for i, cand in enumerate(candidates):
            cand = np.asarray(cand, dtype=int)
            pool[i, : cand.size] = cand[:cap]
        return pool
    inds, dists = bank.tree.query_radius(
        np.asarray(xyz_m, np.float64), r=radius_um * 1e-6, return_distance=True, sort_results=True
    )
    for i, (cand, _) in enumerate(zip(inds, dists)):
        if banned[i]:
            cand = cand[~np.isin(bank.pid[cand], list(banned[i]))]
        pool[i, : min(cap, cand.size)] = cand[:cap]
    return pool


def neighbour_draws(bank, pool, draws=DRAWS, m_max=M_MAX):
    """``draws`` random sets of ``m_max`` of each pool, from the release's fixed seed."""
    rng = np.random.default_rng(NEIGHBOUR_DRAW_SEED)
    for _ in range(draws):
        keys = rng.random(pool.shape)
        keys[pool < 0] = np.inf
        order = np.argsort(keys, axis=1)[:, :m_max]
        chosen = np.take_along_axis(pool, order, axis=1)
        mask = chosen >= 0
        safe = np.where(mask, chosen, 0)
        yield (
            (bank.feat[safe] * mask[:, :, None]).astype(np.float32),
            (bank.xyz[safe] * mask[:, :, None]).astype(np.float32),
            mask,
        )


def predict_network(model, ctx_std, xyz_m, bank, e_mean, e_std, device, pool=None, batch_size=4096):
    """Predictions in feature units as the release predicts: the mean over the neighbour draws."""
    import torch

    if pool is None:
        pool = neighbour_pools(bank, xyz_m)
    model.eval().to(device)
    xyz = np.asarray(xyz_m, np.float32)
    total = np.zeros((len(xyz), len(e_mean)), np.float64)
    n = 0
    with torch.no_grad():
        for e_n, p_n, mask in neighbour_draws(bank, pool):
            for start in range(0, len(xyz), batch_size):
                stop = start + batch_size
                inputs = [torch.as_tensor(a[start:stop], device=device) for a in (ctx_std, xyz, e_n, p_n, mask)]
                _, mu = model(*inputs)
                total[start:stop] += mu.float().cpu().numpy()
            n += 1
    return (total / n) * np.asarray(e_std)[None] + np.asarray(e_mean)[None]


# -------------------------------------------------------------------------------------------------
# Spatial smoothing (Nadaraya-Watson with a Gaussian kernel, the baseline of the channel
# interpolation figure), on a grid so
# that wide kernels stay fast: the training channels and the queries are binned at a quarter of the
# kernel width (25 to 250 um) and the kernel is the Gaussian truncated to a 3-sigma ball, as in
# interpolation_ablation.GaussianKDEPredictor; a query with no training channel in its ball takes the nearest
# channel, as there. Against that exact version, on 4,000 test channels: R2 0.3318 vs 0.3317 at
# 200 um, 0.3492 vs 0.3496 at 500 um.
# -------------------------------------------------------------------------------------------------
class GridSmoother:
    """Kernel regression from the training channels: convolved sums over convolved counts."""

    def __init__(self, xyz_m, y):
        self.xyz = np.asarray(xyz_m, np.float64) * 1e6
        self.y = np.asarray(y, np.float64)
        self.tree = KDTree(self.xyz)

    def predict(self, xyz_m, sigma_um, truncate=3.0):
        from scipy.signal import fftconvolve

        q_um = np.asarray(xyz_m, np.float64) * 1e6
        step = float(np.clip(sigma_um / 4.0, 25.0, 250.0))
        r = int(np.ceil(truncate * sigma_um / step))
        g = np.arange(-r, r + 1) * step
        X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
        d2 = X ** 2 + Y ** 2 + Z ** 2
        kernel = np.where(d2 <= (truncate * sigma_um) ** 2, np.exp(-0.5 * d2 / sigma_um ** 2), 0.0)
        pad = (r + 2) * step
        origin = np.minimum(self.xyz.min(0), q_um.min(0)) - pad
        shape = tuple(np.ceil((np.maximum(self.xyz.max(0), q_um.max(0)) + pad - origin) / step).astype(int) + 1)
        flat = np.ravel_multi_index(np.floor((self.xyz - origin) / step + 0.5).astype(int).T, shape)
        qi = tuple(np.floor((q_um - origin) / step + 0.5).astype(int).T)
        size = int(np.prod(shape))
        out = np.empty((len(q_um), self.y.shape[1]), np.float32)
        empty = np.zeros(len(q_um), bool)
        dens = {}
        for j in range(self.y.shape[1]):
            good = np.isfinite(self.y[:, j])
            key = good.tobytes() if not good.all() else "all"
            if key not in dens:
                dens[key] = fftconvolve(np.bincount(flat[good], minlength=size).astype(float).reshape(shape),
                                        kernel, mode="same")[qi]
            den = dens[key]
            num = fftconvolve(np.bincount(flat[good], self.y[good, j], minlength=size).reshape(shape),
                              kernel, mode="same")[qi]
            ok = den > 1e-6
            out[:, j] = np.where(ok, num / np.where(ok, den, 1.0), np.nan)
            empty |= ~ok
        if empty.any():
            _, nearest = self.tree.query(q_um[empty], k=1)
            sub = out[empty]
            out[empty] = np.where(np.isfinite(sub), sub, self.y[nearest[:, 0]])
        return out


MIN_CHANNELS = (3, 10, 30, 100, 300, 1000, 3000, 10000)


def adaptive_smoothing(train_xyz, val_xyz, val_y, val_kde: dict, test_xyz, test_kde: dict):
    """Gaussian smoothing whose width adapts to the local sampling: at each position, the narrowest
    of the computed widths whose radius sigma holds at least ``m`` training channels (the widest if
    none does). ``m`` is chosen on the validation insertions. Returns the test predictions, m, and
    the share of test channels at each width."""
    tree = KDTree(np.asarray(train_xyz, np.float64))
    sigmas = sorted(val_kde)

    def counts(xyz):
        return np.stack([tree.query_radius(np.asarray(xyz, np.float64), r=s * 1e-6, count_only=True) for s in sigmas], 1)

    def pick(kde, c, m):
        enough = c >= m
        idx = np.where(enough.any(1), enough.argmax(1), len(sigmas) - 1)
        stack = np.stack([kde[s] for s in sigmas])  # [S, N, F]
        return stack[idx, np.arange(len(idx))], idx

    c_val, c_test = counts(val_xyz), counts(test_xyz)
    score = {m: np.mean(ablation.r2_per_feature(val_y, pick(val_kde, c_val, m)[0])) for m in MIN_CHANNELS}
    best = max(score, key=score.get)
    pred, idx = pick(test_kde, c_test, best)
    share = {sigmas[i]: float(np.mean(idx == i)) for i in range(len(sigmas))}
    return pred, best, share, score


# -------------------------------------------------------------------------------------------------
# Scores
# -------------------------------------------------------------------------------------------------
def r2_per_feature(y, pred):
    return ablation.r2_per_feature(y, pred)


def group_scores(r2) -> dict:
    r2 = np.asarray(r2, float)
    out = {"all": float(np.nanmean(r2))}
    for g in GROUPS:
        out[g] = float(np.nanmean(r2[GROUP_INDEX[g]]))
    return out


class InsertionBootstrap:
    """R2 pooled over channels, resampling insertions (or sessions) with replacement.

    Per unit (insertion or session) and feature, the channel count, sum and sum of squares of the
    recorded values, and the residual sum of squares of each method, so that a resample is a
    weighted sum."""

    def __init__(self, y, units, preds: dict, n_boot=2000, seed=0):
        y = np.asarray(y, np.float64)
        self.methods = list(preds)
        keys, inv = np.unique(np.asarray(units).astype(str), return_inverse=True)
        n_units = len(keys)
        self.n = np.zeros((n_units, y.shape[1]))
        self.s1 = np.zeros_like(self.n)
        self.s2 = np.zeros_like(self.n)
        np.add.at(self.n, inv, np.isfinite(y).astype(float))
        np.add.at(self.s1, inv, np.nan_to_num(y))
        np.add.at(self.s2, inv, np.nan_to_num(y) ** 2)
        self.res = {}
        for m, p in preds.items():
            r = np.zeros_like(self.n)
            np.add.at(r, inv, np.nan_to_num((y - np.asarray(p, np.float64)) ** 2))
            self.res[m] = r
        rng = np.random.default_rng(seed)
        self.weights = rng.multinomial(n_units, np.full(n_units, 1.0 / n_units), size=n_boot).astype(float)
        self.n_units = n_units

    def _r2(self, w, res):
        n, s1_, s2 = w @ self.n, w @ self.s1, w @ self.s2
        ss_tot = s2 - s1_ ** 2 / n
        return 1.0 - (w @ res) / ss_tot

    def point(self, method, features=None):
        w = np.ones((1, self.n_units))
        r2 = self._r2(w, self.res[method])[0]
        return float(np.mean(r2 if features is None else r2[features]))

    def samples(self, method, features=None):
        r2 = self._r2(self.weights, self.res[method])
        return r2.mean(1) if features is None else r2[:, features].mean(1)

    def summary(self, method, features=None, versus=None):
        """Point value and 95% interval of a method's mean R2, or of its difference to ``versus``."""
        point = self.point(method, features)
        boot = self.samples(method, features)
        if versus is not None:
            point -= self.point(versus, features)
            boot = boot - self.samples(versus, features)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        return point, float(lo), float(hi)
