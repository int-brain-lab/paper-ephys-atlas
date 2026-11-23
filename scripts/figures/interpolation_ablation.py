"""The interpolation ablation figure and held-out interpolation ablation scores.

Outputs (under the figures directory, outside the repository; see _release.py)
-------
interpolation_model_ablation_scores.csv
interpolation_ablation_coronal.pdf
interpolation_ablation_sagittal.pdf
<results-dir>/ablation_checkpoints/<vintage>/<release content hash>/
    SE_model_merfish_only_bilateral.pt
    SE_model_agea_only_bilateral.pt

The combined MERFISH + AGEA interpolation model is loaded from its Hugging Face
release at revision=<vintage>.

All classical baselines are fitted only on training probes. All scores are
computed only on held-out test probes.
"""

from dataclasses import dataclass
from pathlib import Path
import csv
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.neighbors import KDTree
from iblatlas.atlas import AllenAtlas
from ibl_style.style import figure_style

from ephysatlas.spatial_encoder.utils import (
    AtlasPCAConfig, ContextAtlasManager, LoadInsertionData,
    build_channels_plus_emptyvoxels_with_neighbors, FEATURE_GROUPS, FEATURE_LIST, get_device,
)
from ephysatlas.hemispheres import MIDLINE_X, mirror_xyz_to_hemisphere, mirror_xyz_to_left
from ephysatlas.spatial_encoder.model import NeighborInpaintingModel, train_hybrid
from ephys_atlas.paths import RESULTS_DIR

# Models are loaded from the Hugging Face Hub through the shared figure helpers (a sibling module).
from _release import (
    release_excluded_pids,
    release_training_key,
    CHANNEL_MODEL_REPO_ID,
    CHANNEL_MODEL_TAG,
    VINTAGE,
    channel_release,
    check_features,
    data_dir as DATA_DIR,
    draw_atlas_slice,
    figures_dir as FIGURES_DIR,
)
from channel_interpolation import _safe_percentile_limits, _to_um
from _panel_labels import panel_label, place_panel_labels

METHODS = [
    "Region mean baseline",
    "Region mean baseline (Beryl)",
    "Gaussian KDE 300 µm",
    "Gaussian KDE, adaptive width",
    "Ridge regression",
    "Interpolation: cellular only",
    "Interpolation: molecular only",
    "Interpolation: molecular + cellular",
]
COMBINED_METHOD = METHODS[-1]
# Column titles; the text calls the model the context-conditioned neural network.
METHOD_TITLES = {
    "Region mean baseline": "Cosmos region average",
    "Region mean baseline (Beryl)": "Beryl region average",
    "Gaussian KDE, adaptive width": "Gaussian KDE,\nadaptive width",
    "Interpolation: cellular only": "Context-conditioned NN,\ncellular only",
    "Interpolation: molecular only": "Context-conditioned NN,\nmolecular only",
    "Interpolation: molecular + cellular": "Context-conditioned NN,\nmolecular + cellular",
}
# Tokens of feature names written as abbreviations, and name suffixes the unit already states.
_ABBREVIATIONS = {"psd": "PSD", "rms": "RMS", "lf": "LF", "ap": "AP", "csd": "CSD", "bpr": "BPR", "lfp": "LFP"}
_UNIT_SUFFIXES = ("um", "secs", "s", "per", "m")
# A longer row title puts its unit on a second line, so it stays within its row of slices and
# clear of the panel letter.
_ROW_TITLE_ONE_LINE_CHARS = 24


def _feature_units() -> dict:
    """Unit of every model feature, from the ephysatlas feature schemas' metadata."""
    import inspect

    import ephysatlas.features

    units = {}
    for _, schema in inspect.getmembers(ephysatlas.features, inspect.isclass):
        if not hasattr(schema, "to_schema"):
            continue
        try:
            columns = schema.to_schema().columns
        except Exception:  # noqa: BLE001 - not every class there is a concrete schema
            continue
        for name, column in columns.items():
            meta = column.metadata or {}
            unit = meta.get("transformed_unit") or meta.get("raw_unit")
            if unit:
                units.setdefault(name, unit)
    return units


def feature_title(feature: str, units: dict) -> str:
    """Row title: readable feature name and, when it has one, its unit."""
    tokens = feature.split("_")
    # Unit tokens anywhere after the first (spatial_spread_um_std -> "Spatial spread std").
    tokens = tokens[:1] + [t for t in tokens[1:] if t not in _UNIT_SUFFIXES]
    words = [_ABBREVIATIONS.get(t, t) for t in tokens]
    name = " ".join(words)
    name = name[0].upper() + name[1:]
    unit = units.get(feature, "")
    if unit in ("", "dimensionless", "N/A"):
        return name
    separator = " " if len(name) + len(unit) + 3 <= _ROW_TITLE_ONE_LINE_CHARS else "\n"
    unit = unit.replace("V**2", "$V^2$").replace("um", "µm")
    return f"{name}{separator}[{unit}]"


def select_display_features(score_map) -> tuple:
    """Per feature group (LF, AP, waveform), the feature MERFISH + AGEA predicts best relative to
    every other method: the largest R2(MERFISH + AGEA) minus the best R2 of the other methods."""
    combined = np.asarray(score_map[COMBINED_METHOD], dtype=float)
    others = np.max(
        np.stack([np.asarray(score_map[m], dtype=float) for m in METHODS if m != COMBINED_METHOD]),
        axis=0,
    )
    margin = np.where(np.isfinite(combined - others), combined - others, -np.inf)
    selected = []
    for group, names in FEATURE_GROUPS.items():
        indices = [FEATURE_LIST.index(name) for name in names]
        best = max(indices, key=lambda i: margin[i])
        selected.append(FEATURE_LIST[best])
        agea = np.asarray(score_map["Interpolation: molecular only"], dtype=float)[best]
        print(
            f"[display] {group}: {FEATURE_LIST[best]} -- R2 {combined[best]:.3f} with molecular + cellular, "
            f"{margin[best]:+.3f} over the best other method, {combined[best] - agea:+.3f} over molecular only"
        )
    return tuple(selected)


@dataclass
class Config:
    # Feature tables are downloaded under data_dir, outside the repository.
    data_dir: Path = DATA_DIR

    project: str = "ea_active"
    agg: str = "agg_full"
    vintage: str = VINTAGE

    # Released channel-level model on the Hugging Face Hub (or a local release directory).
    hf_repo_id: str | None = CHANNEL_MODEL_REPO_ID
    hf_token: str | None = None

    # Ablation checkpoints are deliberately NOT stored in the release bundle.
    # They are supplementary-analysis artifacts rather than released models.
    ablation_checkpoint_root: Path = RESULTS_DIR / "ablation_checkpoints"
    # Short content hash of the released combined model, set from the release in main(): the
    # ablations are trained on its context volumes, split and statistics, so a republished release
    # under the same vintage gets fresh ablation checkpoints.
    release_tag: str = ""

    n_cell_pcs: int = 50
    n_gene_pcs: int = 50
    radius_um: int = 500
    m_max: int = 8
    batch_size_train: int = 1024
    batch_size_eval: int = 1024

    # Used only for the two modality-ablation models.
    d_model: int = 128
    nhead: int = 8
    depth: int = 2
    drop: float = 0.15
    # Set from the released model in main(): the ablations share its architecture.
    use_positions: bool = False
    epochs: int = 50
    lr: float = 1e-4
    weight_decay: float = 1e-2
    lambda_ctr: float = 0.1
    pos_radius_um: int = 500
    patience: int = 5

    ridge_alpha: float = 10.0
    min_insertions_per_slice: int = 10
    voxel_size_um: int = 200
    slice_thickness_um: int = 200
    observed_slice_thickness_um: int = 200

    seed: int = 0
    device: torch.device = get_device()

    # MERFISH-only / AGEA-only models are supplementary ablations.
    # The combined model is ALWAYS loaded from its Hugging Face release.
    force_retrain_ablation_models: bool = False
    train_merfish_only_model: bool = True
    train_agea_only_model: bool = True

    # Read by channel_interpolation.py.
    scores_csv: Path = FIGURES_DIR / "interpolation_model_ablation_scores.csv"
    coronal_figure_path: Path = (
        FIGURES_DIR / "interpolation_ablation_coronal.pdf"
    )
    sagittal_figure_path: Path = (
        FIGURES_DIR / "interpolation_ablation_sagittal.pdf"
    )


class BilateralAverageContextManager:
    """Average MERFISH and AGEA PCs across homologous hemispheres (mirrored about the midline)."""

    def __init__(self, base_manager):
        self.base = base_manager

    def __getattr__(self, name):
        return getattr(self.base, name)

    @staticmethod
    def _bilateral(sample, xyz_m, mode):
        left = sample(mirror_xyz_to_hemisphere(xyz_m, -1.0), mode=mode, mirror=False)
        right = sample(mirror_xyz_to_hemisphere(xyz_m, 1.0), mode=mode, mirror=False)
        return {k: 0.5 * (left[k] + right[k]) for k in ("cell_pc", "gene_pc")}

    def sample_context_numpy_m(self, xyz_m, mode="clip"):
        return self._bilateral(self.base.sample_context_numpy_m, np.asarray(xyz_m, np.float32), mode)

    def sample_context_trilinear_m(self, xyz_m, mode="clip"):
        """The context interpolated between voxels, averaged over the two hemispheres."""
        return self._bilateral(self.base.sample_context_trilinear_m, np.asarray(xyz_m, np.float64), mode)


class ContextMaskedModel(torch.nn.Module):
    """Keep the full input shape while hiding one context modality."""
    def __init__(self, model, keep_slice: slice):
        super().__init__()
        self.model = model
        self.keep_slice = keep_slice

    def forward(self, ctx_q, p_q, e_n, p_n, mask_nei):
        masked = torch.zeros_like(ctx_q)
        masked[:, self.keep_slice] = ctx_q[:, self.keep_slice]
        return self.model(masked, p_q, e_n, p_n, mask_nei)


class Predictor:
    def predict(self, xyz_m: np.ndarray, ctx_raw: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError


class RegionMeanPredictor(Predictor):
    """The mean of the training channels in each region of ``mapping`` (Cosmos, or the finer Beryl);
    a region without training channels takes the mean of all of them."""

    def __init__(self, xyz_m, y, brain_atlas, mapping="Cosmos"):
        self.mapping = mapping
        rid = brain_atlas.get_labels(xyz_m, mapping=mapping, mode="clip")
        self.brain_atlas = brain_atlas
        self.global_mean = np.nanmean(y, axis=0)
        self.means = {}
        for r in np.unique(rid):
            vals = y[rid == r]
            if vals.size:
                self.means[int(r)] = np.nanmean(vals, axis=0)

    def predict(self, xyz_m, ctx_raw=None):
        rid = self.brain_atlas.get_labels(xyz_m, mapping=self.mapping, mode="clip")
        return np.stack([self.means.get(int(r), self.global_mean) for r in rid]).astype(np.float32)


class GaussianKDEPredictor(Predictor):
    def __init__(self, xyz_m, y, sigma_um):
        self.xyz = np.asarray(xyz_m, np.float64)
        self.y = np.asarray(y, np.float64)
        self.sigma_m = float(sigma_um) * 1e-6
        self.tree = KDTree(self.xyz)
        self.global_mean = np.nanmean(self.y, axis=0)

    def predict(self, xyz_m, ctx_raw=None, chunk=2048):
        q = np.asarray(xyz_m, np.float64)
        out = np.empty((len(q), self.y.shape[1]), dtype=np.float32)
        # Query in chunks: a 3-sigma ball holds tens of thousands of training channels, and the
        # neighbour lists of every query at once take tens of GB.
        for i0 in range(0, len(q), chunk):
            inds, dists = self.tree.query_radius(
                q[i0:i0 + chunk], r=3*self.sigma_m, return_distance=True, sort_results=True
            )
            for i, (ii, dd) in enumerate(zip(inds, dists), start=i0):
                if len(ii) == 0:
                    _, nearest = self.tree.query(q[i:i+1], k=1)
                    out[i] = self.y[nearest[0, 0]]
                    continue
                w = np.exp(-0.5 * (dd / self.sigma_m) ** 2)
                vals = self.y[ii]
                good = np.isfinite(vals)
                num = np.nansum(vals * w[:, None], axis=0)
                den = np.sum(good * w[:, None], axis=0)
                pred = np.divide(num, den, out=self.global_mean.copy(), where=den > 0)
                out[i] = pred
        return out


class GridSmoother:
    """Kernel regression from the training channels on a grid, so that wide kernels stay fast: the
    training channels and the queries are binned at a quarter of the kernel width (25 to 250 um) and
    the kernel is the Gaussian truncated to a 3-sigma ball, as in GaussianKDEPredictor; a query with
    no training channel in its ball takes the nearest channel, as there. Against that exact version,
    on 4,000 test channels: R2 0.3318 vs 0.3317 at 200 um, 0.3492 vs 0.3496 at 500 um.
    (Also the smoother of scripts/interpolation_evaluation, which imports it from here.)"""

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


# The adaptive-width smoother of Figure S3 (scripts/interpolation_evaluation/common.adaptive_smoothing):
# at each location, the narrowest of these widths whose radius sigma holds at least ADAPTIVE_MIN_CHANNELS
# training channels (the widest if none does). The 100 channels are those the validation insertions
# chose (heldout.py; among 3 to 10,000). Widths up to ADAPTIVE_EXACT_BELOW_UM use the exact smoother,
# wider ones the grid, as in heldout.py.
ADAPTIVE_SIGMAS_UM = (25, 50, 75, 100, 150, 200, 300, 400, 500, 750, 1000, 1500, 2000)
ADAPTIVE_MIN_CHANNELS = 100
ADAPTIVE_EXACT_BELOW_UM = 500


class AdaptiveKDEPredictor(Predictor):
    def __init__(self, xyz_m, y, sigmas_um=ADAPTIVE_SIGMAS_UM, min_channels=ADAPTIVE_MIN_CHANNELS,
                 exact_below_um=ADAPTIVE_EXACT_BELOW_UM):
        self.xyz = np.asarray(xyz_m, np.float64)
        self.y = np.asarray(y, np.float64)
        self.sigmas = sorted(sigmas_um)
        self.min_channels = int(min_channels)
        self.exact_below_um = exact_below_um
        self.tree = KDTree(self.xyz)

    def width_index(self, q):
        """Index into self.sigmas of the width each query uses."""
        counts = np.stack([self.tree.query_radius(q, r=s * 1e-6, count_only=True) for s in self.sigmas], axis=1)
        enough = counts >= self.min_channels
        return np.where(enough.any(axis=1), enough.argmax(axis=1), len(self.sigmas) - 1)

    def predict(self, xyz_m, ctx_raw=None):
        q = np.asarray(xyz_m, np.float64)
        idx = self.width_index(q)
        out = np.empty((len(q), self.y.shape[1]), dtype=np.float32)
        grid = None
        for k, sigma in enumerate(self.sigmas):
            sel = idx == k
            if not sel.any():
                continue
            if sigma <= self.exact_below_um:
                out[sel] = GaussianKDEPredictor(self.xyz, self.y, sigma).predict(q[sel])
            else:
                grid = grid or GridSmoother(self.xyz, self.y)
                out[sel] = grid.predict(q[sel], sigma)
        return out


class RidgePredictor(Predictor):
    def __init__(self, ctx, xyz_m, y, alpha):
        self.x_mean = np.nanmean(ctx, axis=0)
        self.x_std = np.nanstd(ctx, axis=0) + 1e-6
        self.xyz_mean = np.nanmean(xyz_m, axis=0)
        self.xyz_std = np.nanstd(xyz_m, axis=0) + 1e-9
        X = self._design(ctx, xyz_m)
        self.model = Ridge(alpha=alpha)
        self.model.fit(X, y)

    def _design(self, ctx, xyz_m):
        c = (np.asarray(ctx) - self.x_mean) / self.x_std
        p = (np.asarray(xyz_m) - self.xyz_mean) / self.xyz_std
        return np.concatenate([c, p], axis=1)

    def predict(self, xyz_m, ctx_raw=None):
        if ctx_raw is None:
            raise ValueError("Ridge prediction requires raw context.")
        return self.model.predict(self._design(ctx_raw, xyz_m)).astype(np.float32)


class NeuralPredictor(Predictor):
    """Dense inference with the same context normalization used in training."""
    def __init__(self, model, ctx_manager, train_xyz_m, train_y_std, e_mean, e_std,
                 ctx_mean, ctx_std, device, context_slice=None,
                 radius_um=500, m_max=8, batch_size=2048):
        self.model = model.eval().to(device)
        self.ctx_manager = ctx_manager
        self.train_xyz = np.asarray(train_xyz_m, np.float64)
        self.train_y_std = np.asarray(train_y_std, np.float32)
        self.tree = KDTree(self.train_xyz)
        self.e_mean = np.asarray(e_mean, np.float32)
        self.e_std = np.asarray(e_std, np.float32)
        self.ctx_mean = np.asarray(ctx_mean, np.float32)
        self.ctx_std = np.asarray(ctx_std, np.float32)
        self.device = device
        self.context_slice = context_slice
        self.radius_m = radius_um * 1e-6
        self.m_max = m_max
        self.batch_size = batch_size

    def _prepare_context(self, ctx_raw):
        ctx_raw = np.asarray(ctx_raw, dtype=np.float32)
        ctx_std = (ctx_raw - self.ctx_mean[None]) / (self.ctx_std[None] + 1e-8)
        if self.context_slice is not None:
            masked = np.zeros_like(ctx_std)
            masked[:, self.context_slice] = ctx_std[:, self.context_slice]
            ctx_std = masked
        return ctx_std.astype(np.float32)

    @torch.no_grad()
    def predict(self, xyz_m, ctx_raw=None):
        xyz_m = np.asarray(xyz_m, np.float32)
        if ctx_raw is None:
            pack = self.ctx_manager.sample_context_numpy_m(xyz_m, mode="clip")
            ctx_raw = np.concatenate([pack["cell_pc"], pack["gene_pc"]], axis=1)
        ctx_model = self._prepare_context(ctx_raw)
        out = []
        for i0 in range(0, len(xyz_m), self.batch_size):
            q = xyz_m[i0:i0+self.batch_size]
            c = ctx_model[i0:i0+self.batch_size]
            neigh = self.tree.query_radius(q, r=self.radius_m, return_distance=False)
            B = len(q); F = self.train_y_std.shape[1]
            e_n = np.zeros((B, self.m_max, F), np.float32)
            p_n = np.zeros((B, self.m_max, 3), np.float32)
            mask = np.zeros((B, self.m_max), bool)
            for b, ii in enumerate(neigh):
                if len(ii) > self.m_max:
                    d2 = np.sum((self.train_xyz[ii] - q[b][None])**2, axis=1)
                    ii = ii[np.argsort(d2)[:self.m_max]]
                L = len(ii)
                if L:
                    e_n[b, :L] = self.train_y_std[ii]
                    p_n[b, :L] = self.train_xyz[ii]
                    mask[b, :L] = True
            tensors = [
                torch.as_tensor(c, dtype=torch.float32, device=self.device),
                torch.as_tensor(q, dtype=torch.float32, device=self.device),
                torch.as_tensor(e_n, dtype=torch.float32, device=self.device),
                torch.as_tensor(p_n, dtype=torch.float32, device=self.device),
                torch.as_tensor(mask, dtype=torch.bool, device=self.device),
            ]
            _, mu_std = self.model(*tensors)
            out.append(mu_std.float().cpu().numpy() * self.e_std[None] + self.e_mean[None])
        return np.concatenate(out, axis=0)


def loader_arrays(loader, e_mean, e_std, ctx_manager, trilinear=False):
    sample = ctx_manager.sample_context_trilinear_m if trilinear else ctx_manager.sample_context_numpy_m
    xyzs, ys, ctxs = [], [], []
    for batch in loader:
        ctx_q, p_q, _, _, _, has, y_std, *_ = batch
        m = has.bool()
        xyz = p_q[m].cpu().numpy()
        y = y_std[m].cpu().numpy() * e_std[None] + e_mean[None]
        pack = sample(xyz, mode="clip")
        ctx = np.concatenate([pack["cell_pc"], pack["gene_pc"]], axis=1)
        xyzs.append(xyz); ys.append(y); ctxs.append(ctx)
    return np.concatenate(xyzs), np.concatenate(ys), np.concatenate(ctxs)


@torch.no_grad()
def predict_as_released(model, encoder, ctx_manager, xyz_m, e_mean, e_std, ctx_mean, ctx_std, device,
                        batch_size=2048):
    """``[N, F]`` predictions in feature units, the way the release predicts
    (``SpatialEncoder.predict_xyz`` with its options), for any network and its own context.

    The context of ``ctx_manager``, interpolated between voxels, and the mean over the random
    neighbour sets of the release's bank, from a fixed seed: every model sees the same sets, so the
    held-out scores of the release and of its ablations are like for like. Positions belong to no
    insertion of the bank.
    """
    trilinear, draws = encoder.prediction_options()
    xyz = mirror_xyz_to_left(xyz_m).astype(np.float32)
    sample = ctx_manager.sample_context_trilinear_m if trilinear else ctx_manager.sample_context_numpy_m
    pack = sample(xyz, mode="clip")
    ctx = np.concatenate([pack["cell_pc"], pack["gene_pc"]], axis=1).astype(np.float32)
    ctx_mean, ctx_std = np.asarray(ctx_mean, np.float32), np.asarray(ctx_std, np.float32)
    filled = np.abs(ctx).sum(axis=1) != 0
    ctx[filled] = (ctx[filled] - ctx_mean) / (ctx_std + 1e-8)
    pids = np.full(len(xyz), "")
    sets = encoder._neighbour_draws(xyz, pids, draws) if draws else [encoder._neighbours(xyz, pids)]
    model.eval().to(device)
    use_autocast = device.type == "cuda"
    total = np.zeros((len(xyz), len(e_mean)), np.float64)
    n_sets = 0
    for e_n, p_n, mask in sets:
        for start in range(0, len(xyz), batch_size):
            stop = start + batch_size
            inputs = [
                torch.as_tensor(x[start:stop], device=device)
                for x in (ctx, xyz, e_n, p_n, mask)
            ]
            with torch.amp.autocast(device_type=device.type, enabled=use_autocast):
                _, mu_std = model(*inputs)
            total[start:stop] += mu_std.float().cpu().numpy()
        n_sets += 1
    return (total / n_sets) * np.asarray(e_std)[None] + np.asarray(e_mean)[None]


def r2_per_feature(y, pred):
    y = np.asarray(y, float); pred = np.asarray(pred, float)
    ss_res = np.nansum((y-pred)**2, axis=0)
    mean = np.nanmean(y, axis=0)
    ss_tot = np.nansum((y-mean)**2, axis=0)
    return 1.0 - ss_res / np.maximum(ss_tot, 1e-12)


def build_base_model(cfg, f_ctx, f_e, e_mean_t, e_std_t, ctx_mean, ctx_std):
    return NeighborInpaintingModel(
        f_ctx=f_ctx, f_ephys=f_e, f_out=f_e,
        e_mean=e_mean_t, e_std=e_std_t, ctx_mean=ctx_mean, ctx_std=ctx_std,
        d_model=cfg.d_model, nhead=cfg.nhead, depth=cfg.depth, drop=cfg.drop,
        use_positions=cfg.use_positions,
    ).to(cfg.device)


def _resolve_verified_release(cfg):
    """
    Resolve the requested vintage from the Hugging Face Hub (checksums verified on download).

    Returns the release, its local directory, its settings, split and training statistics.
    """
    release = channel_release(cfg.hf_repo_id, CHANNEL_MODEL_TAG, device=cfg.device)
    check_features(release.features, FEATURE_LIST)
    return release, release.dir, release.config, release.split, release.stats


def _apply_release_settings(cfg, release_config):
    """Make data/context/neighborhood settings authoritative from the release."""
    data_cfg = release_config.get("data", {})
    context_cfg = release_config.get("context", {})
    channel_cfg = release_config.get("channel_level", {})
    neighbor_cfg = channel_cfg.get("neighbors", {})

    saved_vintage = str(data_cfg.get("vintage", cfg.vintage))
    if saved_vintage != cfg.vintage:
        raise RuntimeError(
            f"Requested vintage={cfg.vintage}, release contains {saved_vintage}."
        )

    cfg.project = str(data_cfg.get("project", cfg.project))
    cfg.agg = str(data_cfg.get("agg", cfg.agg))
    cfg.n_cell_pcs = int(context_cfg.get("n_cell_pcs", cfg.n_cell_pcs))
    cfg.n_gene_pcs = int(context_cfg.get("n_gene_pcs", cfg.n_gene_pcs))
    cfg.radius_um = int(neighbor_cfg.get("radius_um", cfg.radius_um))
    cfg.m_max = int(neighbor_cfg.get("m_max", cfg.m_max))


def load_released_combined_model(
    *,
    release_dir,
    preprocessing_stats,
    device,
):
    """Load the exact released MERFISH+AGEA spatial encoder from its release directory."""
    from ephysatlas import load_pretrained

    model = load_pretrained(release_dir, device=str(device)).model.to(device).eval()
    for name in ("e_mean", "e_std"):
        if not np.allclose(getattr(model, name).detach().cpu().numpy(), preprocessing_stats[name]):
            raise RuntimeError(f"released {name} disagrees with the model's own buffer")
    print(f"[model] loaded released combined model: {release_dir}")
    return model


def train_or_load_ablation_model(
    cfg,
    *,
    name,
    train_loader,
    val_loader,
    f_ctx,
    f_e,
    e_mean_t,
    e_std_t,
    ctx_mean,
    ctx_std,
    keep_slice,
    enabled=True,
):
    """
    Train/load a supplementary modality-ablation model.

    These checkpoints are intentionally kept outside the Hugging Face release
    because the released combined model is the canonical model.
    """
    out_dir = cfg.ablation_checkpoint_root / cfg.vintage / cfg.release_tag
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"SE_model_{name}.pt"

    seed_offset = {
        "merfish_only_bilateral": 0,
        "agea_only_bilateral": 1,
    }.get(name, 0)
    model_seed = int(cfg.seed + seed_offset)

    np.random.seed(model_seed)
    torch.manual_seed(model_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(model_seed)

    base = build_base_model(
        cfg,
        f_ctx,
        f_e,
        e_mean_t,
        e_std_t,
        ctx_mean,
        ctx_std,
    )
    model = ContextMaskedModel(base, keep_slice).to(cfg.device)

    should_train = bool(
        cfg.force_retrain_ablation_models
        or not ckpt_path.exists()
    )

    if not should_train:
        print(f"[model] loading ablation {name}: {ckpt_path}")
        state = torch.load(
            ckpt_path,
            map_location=cfg.device,
            weights_only=False,
        )
        model.load_state_dict(state["model_state"], strict=True)
        model.eval()
        return model

    if not enabled:
        raise FileNotFoundError(
            f"Ablation checkpoint does not exist for {name}: {ckpt_path}. "
            "Enable training for this ablation."
        )

    print(f"\n[model] training ablation {name}")
    print(f"[model] checkpoint: {ckpt_path}")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    model, meters, best_epoch, best_value = train_hybrid(
        model,
        train_loader,
        val_loader,
        optimizer,
        epochs=cfg.epochs,
        device=cfg.device,
        lambda_sup=1.0,
        lambda_ctr=cfg.lambda_ctr,
        pos_radius_um=cfg.pos_radius_um,
        patience=cfg.patience,
        checkpoint_path=None,
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "meters": meters,
            "best_epoch": best_epoch,
            "best_value": best_value,
            "name": name,
            "keep_slice": {
                "start": keep_slice.start,
                "stop": keep_slice.stop,
                "step": keep_slice.step,
            },
            "data_vintage": cfg.vintage,
            "config": {
                "f_ctx": f_ctx,
                "f_e": f_e,
                "d_model": cfg.d_model,
                "nhead": cfg.nhead,
                "depth": cfg.depth,
                "drop": cfg.drop,
                "use_positions": cfg.use_positions,
                "epochs": cfg.epochs,
                "lr": cfg.lr,
                "weight_decay": cfg.weight_decay,
                "lambda_ctr": cfg.lambda_ctr,
                "pos_radius_um": cfg.pos_radius_um,
                "patience": cfg.patience,
                "seed": model_seed,
            },
        },
        ckpt_path,
    )

    print(
        f"[model] saved {name}: best_epoch={best_epoch}, "
        f"best_value={best_value:.6g}"
    )
    return model


def save_scores(path, score_map):
    # UTF-8 explicitly: the method names carry "µ", and the platform default (cp1252 on Windows)
    # would make the file unreadable as UTF-8 by channel_interpolation.py and pandas.
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["method", "feature", "feature_index", "r2"])
        w.writeheader()
        for method, scores in score_map.items():
            for i, (feature, score) in enumerate(zip(FEATURE_LIST, scores)):
                w.writerow({"method": method, "feature": feature, "feature_index": i, "r2": float(score)})



def _axis_scale_um(brain_atlas, axis):
    scale = {
        "x": brain_atlas.bc.xscale,
        "y": brain_atlas.bc.yscale,
        "z": brain_atlas.bc.zscale,
    }[axis]
    return _to_um(np.asarray(scale, dtype=float))


def _valid_probe_xyz_um(probe_positions):
    xyz_um = _to_um(probe_positions)
    valid = np.isfinite(xyz_um).all(axis=-1) & ~np.all(xyz_um == 0, axis=-1)
    return xyz_um, valid


def _count_insertions_in_slice(probe_positions_um, valid, *, view, coord_um, thickness_um):
    """Count unique probes with at least one valid channel inside the slab."""
    axis = 1 if view == "coronal" else 0
    in_slab = valid & (
        np.abs(probe_positions_um[..., axis] - float(coord_um))
        <= float(thickness_um) / 2
    )
    return int(np.sum(np.any(in_slab, axis=1)))


def _choose_slice_near_center(
    *,
    probe_positions,
    brain_atlas,
    view,
    thickness_um,
    voxel_size_um,
    min_insertions=10,
):
    """
    Select the qualifying slab closest to the anatomical center.

    Coronal candidates vary along AP (y). Sagittal candidates vary along ML
    (x), but only the mirrored left hemisphere (left of the midline) is considered.
    """
    if view not in {"coronal", "sagittal"}:
        raise ValueError(f"Unsupported view: {view}")

    pos_um, valid = _valid_probe_xyz_um(probe_positions)
    pos_um = mirror_xyz_to_left(pos_um / 1e6) * 1e6

    axis_name = "y" if view == "coronal" else "x"
    axis_vals = _axis_scale_um(brain_atlas, axis_name)

    if view == "sagittal":
        axis_vals = axis_vals[axis_vals <= 0]

    lo = np.ceil(np.nanmin(axis_vals) / voxel_size_um) * voxel_size_um
    hi = np.floor(np.nanmax(axis_vals) / voxel_size_um) * voxel_size_um
    candidates = np.arange(lo, hi + voxel_size_um, voxel_size_um, dtype=float)

    # The sagittal center is the midpoint of the canonical left hemisphere,
    # not the x=0 midline. The coronal center is the AP midpoint.
    center_um = 0.5 * (float(np.nanmin(axis_vals)) + float(np.nanmax(axis_vals)))

    records = []
    for coord in candidates:
        n = _count_insertions_in_slice(
            pos_um,
            valid,
            view=view,
            coord_um=coord,
            thickness_um=thickness_um,
        )
        records.append((float(coord), int(n), abs(float(coord) - center_um)))

    qualifying = [r for r in records if r[1] >= int(min_insertions)]
    if qualifying:
        chosen = min(qualifying, key=lambda r: (r[2], -r[1]))
    else:
        # Graceful fallback: maximize insertion count, then prefer the center.
        chosen = min(records, key=lambda r: (-r[1], r[2]))
        print(
            f"[slice selection warning] No {view} slab contained "
            f"{min_insertions} held-out insertions. Using the best available "
            f"slice with {chosen[1]} insertions."
        )

    print(
        f"[slice selection] {view}: coord={chosen[0]:.0f} µm, "
        f"held-out insertions={chosen[1]}, center={center_um:.0f} µm"
    )
    return chosen[0], chosen[1]


def _build_slice_grid(
    *, brain_atlas, view, coord_um, voxel_size_um, slice_thickness_um
):
    """Build either a coronal (x-z) or sagittal (y-z) 200 µm grid."""
    if view not in {"coronal", "sagittal"}:
        raise ValueError(f"Unsupported view: {view}")

    x_atlas = _axis_scale_um(brain_atlas, "x")
    y_atlas = _axis_scale_um(brain_atlas, "y")
    z_atlas = _axis_scale_um(brain_atlas, "z")
    label_raw = brain_atlas.label

    if label_raw.shape != (len(y_atlas), len(x_atlas), len(z_atlas)):
        raise ValueError(
            "Expected brain_atlas.label layout [Y, X, Z], "
            f"got {label_raw.shape}."
        )

    xo, yo, zo = np.argsort(x_atlas), np.argsort(y_atlas), np.argsort(z_atlas)
    x_atlas, y_atlas, z_atlas = x_atlas[xo], y_atlas[yo], z_atlas[zo]
    label = label_raw[np.ix_(yo, xo, zo)]

    def nearest_indices(axis, values):
        idx = np.searchsorted(axis, values)
        idx = np.clip(idx, 1, len(axis) - 1)
        left, right = axis[idx - 1], axis[idx]
        return np.where(np.abs(values - left) <= np.abs(values - right), idx - 1, idx)

    if view == "coronal":
        fixed_axis = y_atlas
        fixed_inds = np.where(
            np.abs(fixed_axis - coord_um) <= slice_thickness_um / 2
        )[0]
        if len(fixed_inds) == 0:
            fixed_inds = np.array([np.argmin(np.abs(fixed_axis - coord_um))])
        coord_actual = float(np.mean(fixed_axis[fixed_inds]))

        h_grid = np.arange(
            np.floor(x_atlas.min() / voxel_size_um) * voxel_size_um,
            np.ceil(x_atlas.max() / voxel_size_um) * voxel_size_um + voxel_size_um,
            voxel_size_um,
        )
        v_grid = np.arange(
            np.floor(z_atlas.min() / voxel_size_um) * voxel_size_um,
            np.ceil(z_atlas.max() / voxel_size_um) * voxel_size_um + voxel_size_um,
            voxel_size_um,
        )
        H, V = np.meshgrid(h_grid, v_grid, indexing="ij")
        hi = nearest_indices(x_atlas, H.ravel())
        vi = nearest_indices(z_atlas, V.ravel())
        inside = np.any(label[fixed_inds, :, :][:, hi, vi] > 0, axis=0)
        mask = inside.reshape(H.shape)
        xyz_um = np.column_stack(
            [H[mask], np.full(mask.sum(), coord_actual), V[mask]]
        )
        horizontal_name = "ML"
    else:
        fixed_axis = x_atlas
        fixed_inds = np.where(
            np.abs(fixed_axis - coord_um) <= slice_thickness_um / 2
        )[0]
        if len(fixed_inds) == 0:
            fixed_inds = np.array([np.argmin(np.abs(fixed_axis - coord_um))])
        coord_actual = float(np.mean(fixed_axis[fixed_inds]))

        h_grid = np.arange(
            np.floor(y_atlas.min() / voxel_size_um) * voxel_size_um,
            np.ceil(y_atlas.max() / voxel_size_um) * voxel_size_um + voxel_size_um,
            voxel_size_um,
        )
        v_grid = np.arange(
            np.floor(z_atlas.min() / voxel_size_um) * voxel_size_um,
            np.ceil(z_atlas.max() / voxel_size_um) * voxel_size_um + voxel_size_um,
            voxel_size_um,
        )
        H, V = np.meshgrid(h_grid, v_grid, indexing="ij")
        hi = nearest_indices(y_atlas, H.ravel())
        vi = nearest_indices(z_atlas, V.ravel())
        inside = np.any(label[:, fixed_inds, :][hi, :, vi] > 0, axis=1)
        mask = inside.reshape(H.shape)
        xyz_um = np.column_stack(
            [np.full(mask.sum(), coord_actual), H[mask], V[mask]]
        )
        horizontal_name = "AP"

    return {
        "view": view,
        "h_grid": h_grid,
        "v_grid": v_grid,
        "rid_mask": mask,
        "slice_xyz_um": xyz_um,
        "coord_um_actual": coord_actual,
        "horizontal_name": horizontal_name,
    }


def _observed_voxel_average_image_view(
    *, ephys, probe_positions_um, feature_list, feature,
    h_grid, v_grid, coord_um_actual, observed_slice_thickness_um, view
):
    xyz = np.asarray(probe_positions_um).reshape(-1, 3)
    eph = np.asarray(ephys).reshape(-1, np.asarray(ephys).shape[-1])
    valid = np.isfinite(xyz).all(axis=1) & ~np.all(xyz == 0, axis=1)

    fixed_axis = 1 if view == "coronal" else 0
    horizontal_axis = 0 if view == "coronal" else 1
    in_slice = valid & (
        np.abs(xyz[:, fixed_axis] - coord_um_actual)
        <= observed_slice_thickness_um / 2
    )
    xyz, eph = xyz[in_slice], eph[in_slice]

    sums = np.zeros((len(h_grid), len(v_grid)), dtype=float)
    counts = np.zeros_like(sums)
    if len(xyz) == 0:
        return np.full_like(sums, np.nan)

    def nearest(axis, vals):
        idx = np.searchsorted(axis, vals)
        idx = np.clip(idx, 1, len(axis) - 1)
        return np.where(
            np.abs(vals - axis[idx - 1]) <= np.abs(vals - axis[idx]),
            idx - 1,
            idx,
        )

    hi = nearest(h_grid, xyz[:, horizontal_axis])
    vi = nearest(v_grid, xyz[:, 2])
    vals = eph[:, feature_list.index(feature)]
    good = np.isfinite(vals)
    np.add.at(sums, (hi[good], vi[good]), vals[good])
    np.add.at(counts, (hi[good], vi[good]), 1)
    out = np.full_like(sums, np.nan)
    out[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return out


def _draw_slice_heatmap_view(
    *, fig, ax, img, grid, voxel_size_um, title, cmap, vmin, vmax, brain_atlas
):
    draw_atlas_slice(ax, brain_atlas, int(grid["coord_um_actual"]), view=grid["view"])
    im = ax.imshow(
        img.T,
        origin="lower",
        extent=[
            grid["h_grid"].min() - voxel_size_um / 2,
            grid["h_grid"].max() + voxel_size_um / 2,
            grid["v_grid"].min() - voxel_size_um / 2,
            grid["v_grid"].max() + voxel_size_um / 2,
        ],
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_title(title, pad=2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.axis("off")
    return im


def plot_supplementary_view(
    cfg,
    predictors,
    score_map,
    test_ephys,
    test_positions,
    ctx_manager,
    brain_atlas,
    *,
    view,
    coord_um,
    n_insertions,
    save_path,
    display_features,
):
    figure_style()
    units = _feature_units()
    grid = _build_slice_grid(
        brain_atlas=brain_atlas,
        view=view,
        coord_um=coord_um,
        voxel_size_um=cfg.voxel_size_um,
        slice_thickness_um=cfg.slice_thickness_um,
    )

    xyz_um = grid["slice_xyz_um"]
    xyz_m_left = mirror_xyz_to_left(xyz_um / 1e6)
    # Ridge uses the bilateral-average context used for the ablation analysis.
    # NeuralPredictor instances sample from their own context manager:
    #   - modality ablations -> bilateral-average manager
    #   - released combined model -> exact release manager
    pack = ctx_manager.sample_context_numpy_m(xyz_m_left, mode="clip")
    ctx_left_bilateral = np.concatenate(
        [pack["cell_pc"], pack["gene_pc"]],
        axis=1,
    )

    pred_all = {}
    for name, predictor in predictors.items():
        if isinstance(predictor, RidgePredictor):
            pred_all[name] = predictor.predict(
                xyz_m_left,
                ctx_left_bilateral,
            )
        else:
            pred_all[name] = predictor.predict(
                xyz_m_left,
                None,
            )

    fig = plt.figure(figsize=(17.5, 6.8))
    gs = fig.add_gridspec(
        len(display_features),
        len(METHODS) + 2,
        width_ratios=[1] * len(METHODS) + [1, 0.05],
        hspace=0.13,
        wspace=0.025,
    )

    test_positions_left_um = _to_um(mirror_xyz_to_left(test_positions))
    for row, feature in enumerate(display_features):
        row_title = feature_title(feature, units)
        fi = FEATURE_LIST.index(feature)
        obs = _observed_voxel_average_image_view(
            ephys=test_ephys,
            probe_positions_um=test_positions_left_um,
            feature_list=FEATURE_LIST,
            feature=feature,
            h_grid=grid["h_grid"],
            v_grid=grid["v_grid"],
            coord_um_actual=grid["coord_um_actual"],
            observed_slice_thickness_um=cfg.observed_slice_thickness_um,
            view=view,
        )

        imgs = []
        for method in METHODS:
            img = np.full(grid["rid_mask"].shape, np.nan)
            img[grid["rid_mask"]] = pred_all[method][:, fi]
            imgs.append(img)

        finite = [im[np.isfinite(im)] for im in imgs + [obs] if np.isfinite(im).any()]
        vals = np.concatenate(finite)
        vmin, vmax = _safe_percentile_limits(vals)

        last = None
        for col, (method, img) in enumerate(zip(METHODS, imgs)):
            ax = fig.add_subplot(gs[row, col])
            title = f"{METHOD_TITLES.get(method, method)}\n$R^2$ = {float(score_map[method][fi]):.3f}"
            last = _draw_slice_heatmap_view(
                fig=fig,
                brain_atlas=brain_atlas,
                ax=ax,
                img=img,
                grid=grid,
                voxel_size_um=cfg.voxel_size_um,
                title=title,
                cmap="inferno",
                vmin=vmin,
                vmax=vmax,
            )
            if col == 0:
                ax.text(
                    -0.04, 0.5, row_title,
                    transform=ax.transAxes,
                    rotation=90,
                    ha="right",
                    va="center",
                )
                if row == 0:
                    # The two views form one supplementary figure: coronal a, sagittal b.
                    panel_label(ax, "a" if view == "coronal" else "b")

        ax_obs = fig.add_subplot(gs[row, len(METHODS)])
        last = _draw_slice_heatmap_view(
            fig=fig,
            brain_atlas=brain_atlas,
            ax=ax_obs,
            img=obs,
            grid=grid,
            voxel_size_um=cfg.voxel_size_um,
            title="Held-out observations\nmirrored to the left",
            cmap="inferno",
            vmin=vmin,
            vmax=vmax,
        )
        cax = fig.add_subplot(gs[row, len(METHODS) + 1])
        fig.colorbar(last, cax=cax)

    axis_label = "AP" if view == "coronal" else "ML"
    fig.suptitle(
        f"{view.capitalize()} view: {axis_label} = {grid['coord_um_actual']:.0f} µm "
        f"({n_insertions} held-out insertions)",
        y=0.995,
    )
    fig.subplots_adjust(left=0.035, right=0.985, top=0.94, bottom=0.025)
    place_panel_labels(fig)
    fig.savefig(save_path, dpi=600, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    cfg = Config(
        # False = reuse existing supplementary ablation checkpoints when present.
        force_retrain_ablation_models=False,
        train_merfish_only_model=True,
        train_agea_only_model=True,
        seed=0,
    )

    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    brain_atlas = AllenAtlas()

    # ================================================================
    # Resolve the canonical combined model release.
    # ================================================================
    (
        release,
        release_dir,
        release_config,
        split_manifest,
        release_preprocessing_stats,
    ) = _resolve_verified_release(cfg)

    _apply_release_settings(cfg, release_config)
    # The checkpoints of the ablations trained against this release (see release_training_key).
    cfg.release_tag = release_training_key(release_dir)

    print(f"[release] release: {release_dir}")
    print(f"[release] vintage: {cfg.vintage}")

    released_combined = load_released_combined_model(
        release_dir=release_dir,
        preprocessing_stats=release_preprocessing_stats,
        device=cfg.device,
    )
    cfg.use_positions = bool(released_combined.use_positions)

    # ================================================================
    # Frozen PCA volumes from the release.
    # ================================================================
    base_ctx_manager = ContextAtlasManager(
        AtlasPCAConfig(
            n_cell_pcs=cfg.n_cell_pcs,
            n_gene_pcs=cfg.n_gene_pcs,
        ),
        regenerate_context=False,
        output_dir=release.context_dir,
    )

    # The supplementary ablations intentionally average homologous
    # hemispheres, preserving the behavior of the previous analysis.
    bilateral_ctx_manager = BilateralAverageContextManager(
        base_ctx_manager
    )

    # ================================================================
    # Source data from the same vintage.
    # ================================================================
    pid_names, ephys, positions, _ = LoadInsertionData(
        project=cfg.project,
        agg=cfg.agg,
        VINTAGE=cfg.vintage,
        path_data=cfg.data_dir,
        exclude_pids=release_excluded_pids(),
    )
    pid_names = [str(x) for x in pid_names]

    # ================================================================
    # A. Exact released-model loaders.
    #
    # These use:
    #   - exact saved PID split
    #   - exact saved context normalization
    #   - exact saved ephys clipping/normalization
    #   - standard mirrored-left context used by the released model
    # ================================================================
    release_loaders = build_channels_plus_emptyvoxels_with_neighbors(
        base_ctx_manager,
        ephys,
        positions,
        RADIUS_UM=cfg.radius_um,
        M_MAX=cfg.m_max,
        pid_names=pid_names,
        batch_size_train=cfg.batch_size_train,
        batch_size_eval=cfg.batch_size_eval,
        seed=cfg.seed,
        split_manifest=split_manifest,
        preprocessing_stats=release_preprocessing_stats,
    )

    (
        release_train_loader,
        _,
        _,
        release_test_loader,
        release_e_mean_t,
        release_e_std_t,
        release_ctx_mean_t,
        release_ctx_std_t,
        release_split_info,
    ) = release_loaders

    # ================================================================
    # B. Bilateral-context loaders for the supplementary ablations.
    #
    # We preserve the released split and all EPHYS preprocessing, but
    # recompute context mean/std because bilateral averaging changes the
    # context distribution relative to the canonical released model.
    # ================================================================
    bilateral_stats = {
        key: value
        for key, value in release_preprocessing_stats.items()
        if key not in {"ctx_mean", "ctx_std"}
    }

    bilateral_loaders = build_channels_plus_emptyvoxels_with_neighbors(
        bilateral_ctx_manager,
        ephys,
        positions,
        RADIUS_UM=cfg.radius_um,
        M_MAX=cfg.m_max,
        pid_names=pid_names,
        batch_size_train=cfg.batch_size_train,
        batch_size_eval=cfg.batch_size_eval,
        seed=cfg.seed,
        split_manifest=split_manifest,
        preprocessing_stats=bilateral_stats,
    )

    (
        train_loader,
        _,
        val_loader,
        test_loader,
        e_mean_t,
        e_std_t,
        ctx_mean,
        ctx_std,
        split_info,
    ) = bilateral_loaders

    # Both loader families MUST correspond to the same held-out PIDs.
    if (
        list(split_info["p_te_names"])
        != list(release_split_info["p_te_names"])
    ):
        raise RuntimeError(
            "Released and bilateral loaders do not use the same test PIDs."
        )

    e_mean = e_mean_t.cpu().numpy()
    e_std = e_std_t.cpu().numpy()

    release_e_mean = release_e_mean_t.cpu().numpy()
    release_e_std = release_e_std_t.cpu().numpy()

    # Classical baselines + Ridge use the bilateral-analysis loaders.
    train_xyz, train_y, train_ctx = loader_arrays(
        train_loader,
        e_mean,
        e_std,
        bilateral_ctx_manager,
    )
    # The held-out context as the release samples it, so that Ridge is compared like for like.
    trilinear = release.wrapper.prediction_options()[0]
    test_xyz, test_y, test_ctx = loader_arrays(
        test_loader,
        e_mean,
        e_std,
        bilateral_ctx_manager,
        trilinear=trilinear,
    )

    if (
        np.nanmax(train_xyz[:, 0]) > MIDLINE_X + 1e-10
        or np.nanmax(test_xyz[:, 0]) > MIDLINE_X + 1e-10
    ):
        raise RuntimeError(
            "Training/test coordinates were not fully mirrored to the left of the midline."
        )

    print(
        "[mirroring] all ephys coordinates are left of the midline; "
        "ablation/Ridge context PCs are bilateral averages"
    )

    # Neighbor bank for bilateral ablation models.
    collate = train_loader.collate_fn
    bank_xyz = np.asarray(collate.bank_xyz, np.float32)
    bank_y_std = np.asarray(collate.bank_feat, np.float32)

    # Exact released-model train bank for dense combined-model inference.
    release_collate = release_train_loader.collate_fn
    release_bank_xyz = np.asarray(
        release_collate.bank_xyz,
        np.float32,
    )
    release_bank_y_std = np.asarray(
        release_collate.bank_feat,
        np.float32,
    )

    f_ctx = int(ctx_mean.numel())
    f_e = int(e_mean_t.numel())
    n_cell = cfg.n_cell_pcs

    if f_e != len(FEATURE_LIST):
        raise RuntimeError(
            f"Feature mismatch: loader={f_e}, FEATURE_LIST={len(FEATURE_LIST)}"
        )

    # Context concatenation:
    # [MERFISH PCs (0:n_cell), AGEA PCs (n_cell:f_ctx)]
    merfish_model = train_or_load_ablation_model(
        cfg,
        name="merfish_only_bilateral",
        keep_slice=slice(0, n_cell),
        enabled=cfg.train_merfish_only_model,
        train_loader=train_loader,
        val_loader=val_loader,
        f_ctx=f_ctx,
        f_e=f_e,
        e_mean_t=e_mean_t,
        e_std_t=e_std_t,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
    )

    agea_model = train_or_load_ablation_model(
        cfg,
        name="agea_only_bilateral",
        keep_slice=slice(n_cell, f_ctx),
        enabled=cfg.train_agea_only_model,
        train_loader=train_loader,
        val_loader=val_loader,
        f_ctx=f_ctx,
        f_e=f_e,
        e_mean_t=e_mean_t,
        e_std_t=e_std_t,
        ctx_mean=ctx_mean,
        ctx_std=ctx_std,
    )

    # ================================================================
    # Predictors
    # ================================================================
    predictors = {
        METHODS[0]: RegionMeanPredictor(
            train_xyz,
            train_y,
            brain_atlas,
        ),
        METHODS[1]: RegionMeanPredictor(
            train_xyz,
            train_y,
            brain_atlas,
            mapping="Beryl",
        ),
        # The single width the validation insertions chose (300 um; heldout.py), and the adaptive width.
        METHODS[2]: GaussianKDEPredictor(
            train_xyz,
            train_y,
            300,
        ),
        METHODS[3]: AdaptiveKDEPredictor(
            train_xyz,
            train_y,
        ),
        METHODS[4]: RidgePredictor(
            train_ctx,
            train_xyz,
            train_y,
            cfg.ridge_alpha,
        ),
        METHODS[5]: NeuralPredictor(
            merfish_model,
            bilateral_ctx_manager,
            bank_xyz,
            bank_y_std,
            e_mean,
            e_std,
            ctx_mean.cpu().numpy(),
            ctx_std.cpu().numpy(),
            cfg.device,
            context_slice=slice(0, n_cell),
            radius_um=cfg.radius_um,
            m_max=cfg.m_max,
        ),
        METHODS[6]: NeuralPredictor(
            agea_model,
            bilateral_ctx_manager,
            bank_xyz,
            bank_y_std,
            e_mean,
            e_std,
            ctx_mean.cpu().numpy(),
            ctx_std.cpu().numpy(),
            cfg.device,
            context_slice=slice(n_cell, f_ctx),
            radius_um=cfg.radius_um,
            m_max=cfg.m_max,
        ),
        METHODS[7]: NeuralPredictor(
            released_combined,
            base_ctx_manager,
            release_bank_xyz,
            release_bank_y_std,
            release_e_mean,
            release_e_std,
            release_ctx_mean_t.cpu().numpy(),
            release_ctx_std_t.cpu().numpy(),
            cfg.device,
            context_slice=None,
            radius_um=cfg.radius_um,
            m_max=cfg.m_max,
        ),
    }

    # ================================================================
    # Held-out scores
    # ================================================================
    score_map = {}

    for method in METHODS[:5]:
        print(f"Evaluating {method}")
        pred = predictors[method].predict(
            test_xyz,
            test_ctx if method == METHODS[4] else None,
        )
        score_map[method] = r2_per_feature(
            test_y,
            pred,
        )
        print(
            f"  mean R2 = {np.nanmean(score_map[method]):.4f}"
        )

    # Bilateral modality-ablation models.
    for method, model in {
        METHODS[5]: merfish_model,
        METHODS[6]: agea_model,
    }.items():
        print(f"Evaluating {method} on the bilateral context, as the release predicts")
        score_map[method] = r2_per_feature(
            test_y,
            predict_as_released(
                model,
                release.wrapper,
                bilateral_ctx_manager,
                test_xyz,
                e_mean,
                e_std,
                ctx_mean.cpu().numpy(),
                ctx_std.cpu().numpy(),
                cfg.device,
            ),
        )
        print(
            f"  mean R2 = {np.nanmean(score_map[method]):.4f}"
        )

    # Canonical released combined model: exact release test loader.
    print(
        f"Evaluating {METHODS[7]} using released model "
        f"revision={cfg.vintage}"
    )
    release_xyz, release_y, _ = loader_arrays(
        release_test_loader,
        release_e_mean,
        release_e_std,
        base_ctx_manager,
    )
    score_map[METHODS[7]] = r2_per_feature(
        release_y,
        release.wrapper.predict_xyz(release_xyz),
    )
    print(
        f"  mean R2 = {np.nanmean(score_map[METHODS[7]]):.4f}"
    )

    save_scores(
        cfg.scores_csv,
        score_map,
    )
    display_features = select_display_features(score_map)

    # Exact released test PIDs are authoritative for displayed observations.
    test_ids = np.asarray(
        release_split_info["p_te_ids"],
        dtype=int,
    )
    test_ephys = ephys[test_ids]
    test_positions = positions[test_ids]

    coronal_coord_um, coronal_n = _choose_slice_near_center(
        probe_positions=test_positions,
        brain_atlas=brain_atlas,
        view="coronal",
        thickness_um=cfg.observed_slice_thickness_um,
        voxel_size_um=cfg.voxel_size_um,
        min_insertions=cfg.min_insertions_per_slice,
    )

    sagittal_coord_um, sagittal_n = _choose_slice_near_center(
        probe_positions=test_positions,
        brain_atlas=brain_atlas,
        view="sagittal",
        thickness_um=cfg.observed_slice_thickness_um,
        voxel_size_um=cfg.voxel_size_um,
        min_insertions=cfg.min_insertions_per_slice,
    )

    plot_supplementary_view(
        cfg,
        predictors,
        score_map,
        test_ephys,
        test_positions,
        bilateral_ctx_manager,
        brain_atlas,
        view="coronal",
        coord_um=coronal_coord_um,
        n_insertions=coronal_n,
        save_path=cfg.coronal_figure_path,
        display_features=display_features,
    )

    plot_supplementary_view(
        cfg,
        predictors,
        score_map,
        test_ephys,
        test_positions,
        bilateral_ctx_manager,
        brain_atlas,
        view="sagittal",
        coord_um=sagittal_coord_um,
        n_insertions=sagittal_n,
        save_path=cfg.sagittal_figure_path,
        display_features=display_features,
    )

    print(f"saved {cfg.scores_csv}")
    print(f"saved {cfg.coronal_figure_path}")
    print(f"saved {cfg.sagittal_figure_path}")




if __name__ == "__main__":
    main()
