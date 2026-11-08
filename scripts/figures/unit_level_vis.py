"""Shared helpers of the unit-level figures (the unit-level atlas and unit-model validation figures).

A *method* is a dict naming how it predicts the waveform features of units at a position:

* ``{"method_kind": "hierarchical", "context_model": ..., "readout": ...}`` -- the unit-level model:
  a sub-type drawn from the sub-type weights at the position, then one of its TRAIN members;
* ``{"method_kind": "cosmos_gaussian" | "beryl_gaussian", "baseline": RegionalGaussianBaseline}``
  and ``{"method_kind": "kde", "baseline": SpatialKDEBaseline}`` -- latent baselines, whose draws
  are decoded by the autoencoder and their features extracted;
* ``{"method_kind": "train_marginal"}`` -- the location-agnostic reference: TRAIN units drawn at
  random, whatever the position.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import torch
from iblatlas.atlas import AllenAtlas
from scipy.special import logsumexp

from ephysatlas.unit_level_encoder.data import infer_training_hemisphere_sign, mirror_xyz_to_hemisphere
from ephysatlas.unit_level_encoder.pipeline import model_space_waveform_features
from ephysatlas.unit_level_encoder.waveform_features import (
    FEATURE_NAMES,
    extract_generated_waveform_features,
    modal_channel_layout,
)

# Monte Carlo draws per region for the decoded expectation of a regional Gaussian (maps).
REGIONAL_MC_SAMPLES = 128
# Features recorded on a grid (spike width: one sample, 33 us). The held-out NLL adds uniform
# jitter of one grid step to the observed and the predicted values, so that the KDE bandwidth
# floor does not reward or penalize methods for sharing the grid.
QUANTIZED_FEATURES = ("spike_width_secs",)


def _decode_waveform_scaled_latents(ae, scaler, z_scaled, cfg):
    """Decode standardized latents to waveforms, max-abs normalized like the recorded ones.

    The autoencoder is trained on waveforms scaled to a maximum absolute value of one, and the
    recorded units' features are extracted from those. A reconstruction does not keep that scale
    exactly (its peak is typically lower), so each decoded waveform is rescaled to it before its
    features are extracted: otherwise every amplitude-dependent feature (the slopes) of a decoded
    sample would be shrunk toward zero.
    """
    z_scaled = np.asarray(z_scaled, np.float32)
    raw = scaler.inverse_transform(z_scaled).astype(np.float32)
    out = []
    with torch.no_grad():
        for start in range(0, len(raw), cfg.eval_batch_size):
            joint = torch.from_numpy(raw[start:start + cfg.eval_batch_size]).to(cfg.device)
            lat = ae.split_joint_latent(joint, cfg.modality_latent_dim)
            out.append(ae.decode(lat)["waveform"].cpu().numpy())
    if not out:
        return np.empty((0, *cfg.waveform_shape), np.float32)
    wave = np.concatenate(out).astype(np.float32)
    return wave / np.maximum(np.abs(wave).max(axis=(1, 2), keepdims=True), 1e-12)


def get_model_space_waveform_features(data, cfg):
    """Features extracted from the exact normalized waveforms seen by the autoencoder.

    The prepared ``data.waveform_features`` array is sourced primarily from the IBL cluster table
    and is in the original waveform amplitude convention. The autoencoder, however, is trained on
    per-unit max-abs normalized waveforms, and features extracted from decoded waveforms live in
    that convention, so every method and the members readout use these
    (``ephysatlas.unit_level_encoder.pipeline``, cached once).
    """
    return model_space_waveform_features(data, cfg)


def _decoded_channel_layout(data):
    """Channel positions for decoded waveforms: the layout most TRAIN units share.

    A decoded waveform belongs to no recorded unit; its spatial_spread_um is measured on the most
    common training-unit layout.
    """
    return modal_channel_layout(data.channel_xy_um, mask=data.split == 0)


def _feature_eval_transform(data, cfg):
    """TRAIN mean and standard deviation of the continuous features, in the model's convention."""
    train = data.split == 0
    feat = np.asarray(get_model_space_waveform_features(data, cfg)[train], np.float64)
    mu = np.mean(feat[:, :-1], axis=0)
    sd = np.maximum(np.std(feat[:, :-1], axis=0), 1e-12)
    return mu, sd


def feature_quantization_steps(data, cfg) -> dict:
    """``{feature index: grid step}`` of the quantized features, from the TRAIN units."""
    names = list(data.waveform_feature_names)
    feats = get_model_space_waveform_features(data, cfg)[data.split == 0]
    return {
        names.index(f): float(np.median(np.diff(np.unique(feats[:, names.index(f)]))))
        for f in QUANTIZED_FEATURES
        if f in names
    }


def _axis_grid(limits_m, step_um):
    lo, hi = sorted(np.asarray(limits_m, dtype=float))
    step_m = float(step_um) * 1e-6
    start = np.ceil(lo / step_m) * step_m
    stop = np.floor(hi / step_m) * step_m
    return np.arange(start, stop + 0.5 * step_m, step_m, dtype=np.float32)


def _atlas_slice_voxels(brain_atlas, view, coord_um, voxel_size_um):
    coord_m = float(coord_um) * 1e-6
    if view == "coronal":
        xs = _axis_grid(brain_atlas.bc.xlim, voxel_size_um)
        zs = _axis_grid(brain_atlas.bc.zlim, voxel_size_um)
        xx, zz = np.meshgrid(xs, zs, indexing="xy")
        xyz = np.column_stack([xx.ravel(), np.full(xx.size, coord_m, np.float32), zz.ravel()])
    elif view == "sagittal":
        ys = _axis_grid(brain_atlas.bc.ylim, voxel_size_um)
        zs = _axis_grid(brain_atlas.bc.zlim, voxel_size_um)
        yy, zz = np.meshgrid(ys, zs, indexing="xy")
        xyz = np.column_stack([np.full(yy.size, coord_m, np.float32), yy.ravel(), zz.ravel()])
    else:
        raise ValueError(view)
    cosmos = np.asarray(brain_atlas.get_labels(xyz, mapping="Cosmos"), np.int64)
    keep = cosmos != 0
    xyz = xyz[keep].astype(np.float32)
    cosmos = cosmos[keep]
    beryl = np.asarray(brain_atlas.get_labels(xyz, mapping="Beryl"), np.int64)
    return xyz, cosmos, beryl


def _raw_context_for_atlas_voxels(xyz_m, data, cfg):
    from ephysatlas.spatial_encoder.utils import AtlasPCAConfig, ContextAtlasManager
    manager = ContextAtlasManager(
        AtlasPCAConfig(n_cell_pcs=int(cfg.n_cell_pcs), n_gene_pcs=int(cfg.n_gene_pcs)),
        regenerate_context=False,
        output_dir=Path(cfg.prepared_data_dir) / "context_atlas",
    )
    pack = manager.sample_context_numpy_m(np.asarray(xyz_m, np.float32), mode="clip")
    cell = np.asarray(pack["cell_pc"], np.float32)[:, :cfg.n_cell_pcs]
    gene = np.asarray(pack["gene_pc"], np.float32)[:, :cfg.n_gene_pcs]
    context = np.concatenate([cell, gene], axis=1).astype(np.float32)
    if context.shape[1] != data.context.shape[1]:
        raise RuntimeError(f"Atlas context dim {context.shape[1]} != unit context dim {data.context.shape[1]}")
    return context


def _canonical_model_xyz(xyz_m, data, cfg):
    """Return coordinates used by every spatial predictor.

    The plotted coordinates remain bilateral, but the model is queried only on
    the canonical hemisphere. Therefore predictions on the opposite hemisphere
    are exact mirrored copies rather than independent extrapolations.
    """
    xyz = np.asarray(xyz_m, np.float32)
    if not bool(getattr(cfg, "mirror_x_to_single_hemisphere", False)):
        return xyz
    sign = float(getattr(cfg, "mirror_x_sign", infer_training_hemisphere_sign(data.xyz_m, data.split)))
    return mirror_xyz_to_hemisphere(xyz, sign)


def _labels_for_model_xyz(brain_atlas, model_xyz):
    cosmos = np.asarray(brain_atlas.get_labels(model_xyz, mapping="Cosmos"), np.int64)
    beryl = np.asarray(brain_atlas.get_labels(model_xyz, mapping="Beryl"), np.int64)
    return cosmos, beryl


def _decode_features_for_scaled_latents(ae, scaler, z_scaled, cfg, layout):
    """Decode standardized latent vectors and extract waveform features on ``layout``."""
    wave = _decode_waveform_scaled_latents(ae, scaler, z_scaled, cfg)
    feat, _ = extract_generated_waveform_features(
        wave,
        layout,
        sampling_rate_hz=cfg.waveform_sampling_rate_hz,
    )
    return feat.astype(np.float32)


def _regional_feature_expectations(ae, scaler, baseline, region_ids, cfg, seed, layout):
    """Stable feature expectation for each requested regional Gaussian."""
    rng = np.random.default_rng(int(seed))
    lookup = {}
    for rid in np.unique(np.asarray(region_ids, int)):
        mu, var = baseline._params(int(rid))
        z = mu[None, :] + rng.normal(size=(REGIONAL_MC_SAMPLES, len(mu))) * np.sqrt(var)[None, :]
        lookup[int(rid)] = _decode_features_for_scaled_latents(
            ae, scaler, np.asarray(z, np.float32), cfg, layout
        ).mean(axis=0)
    return lookup


def _autoencoder_tag(ae) -> str:
    """Short hash of the autoencoder's weights, for caches of decoded waveforms."""
    digest = hashlib.sha1()
    for name, tensor in sorted(ae.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()[:12]


def _kde_train_center_features(ae, scaler, baseline, cfg, layout):
    """Features of KDE latent centers, computed once and cached.

    For the spatial KDE, the latent conditional mean is the spatially weighted
    mean of its TRAIN centers. We decode every stored TRAIN center once and spatially
    average its waveform features with the exact KDE neighbor weights.
    """
    path = (
        Path(cfg.prepared_data_dir)
        / f"kde_train_center_waveform_features_maxabs_{_autoencoder_tag(ae)}.npy"
    )
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if cached.shape == (len(baseline.z_train), len(FEATURE_NAMES)):
            return cached.astype(np.float32, copy=False)
    print("[feature slices] decoding KDE TRAIN centers once ...")
    feat = _decode_features_for_scaled_latents(
        ae, scaler, np.asarray(baseline.z_train, np.float32), cfg, layout
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, feat.astype(np.float32), allow_pickle=False)
    return feat.astype(np.float32, copy=False)


def _mean_features_at_voxels(ae, scaler, xyz_m, cosmos, beryl, data, cfg, spec):
    """``[n, n_features]`` expected waveform features each method predicts at voxels.

    The unit-level model mixes each sub-type's expected (member-mean) features with the sub-type
    weights of the voxel's context. The KDE mixes the decoded features of its TRAIN centers with
    its spatial weights; the regional Gaussians use stable per-region decoded expectations.
    """
    kind = spec["method_kind"]
    model_xyz = _canonical_model_xyz(xyz_m, data, cfg)
    if kind == "hierarchical":
        context = _raw_context_for_atlas_voxels(model_xyz, data, cfg)
        return spec["readout"].expected(spec["context_model"].weights_for_context(context))
    if kind in ("cosmos_gaussian", "beryl_gaussian"):
        labels = cosmos if kind == "cosmos_gaussian" else beryl
        lookup = _regional_feature_expectations(
            ae, scaler, spec["baseline"], labels, cfg,
            seed=int(cfg.feature_slice_seed) + (1701 if kind == "cosmos_gaussian" else 1702),
            layout=_decoded_channel_layout(data),
        )
        return np.stack([lookup[int(r)] for r in labels]).astype(np.float32)
    if kind == "kde":
        centers = _kde_train_center_features(ae, scaler, spec["baseline"], cfg, _decoded_channel_layout(data))
        ind, spatial_w = spec["baseline"]._neighbors(model_xyz)
        return np.sum(centers[ind] * spatial_w[:, :, None], axis=1).astype(np.float32)
    raise ValueError(kind)


def reconstruction_examples_all_modalities(ae, data, cfg, *, n_examples=2, seed=0):
    """Return held-out observation/reconstruction pairs for waveform, ACG and population coupling."""
    test = np.flatnonzero(data.split == 2)
    rng = np.random.default_rng(int(seed))
    ids = rng.choice(test, size=min(int(n_examples), len(test)), replace=False)
    with torch.no_grad():
        w = torch.from_numpy(data.waveforms[ids]).to(cfg.device)
        a = torch.from_numpy(data.acgs[ids]).to(cfg.device)
        s = torch.from_numpy(data.stpc[ids]).to(cfg.device)
        rec = ae.decode(ae.encode(w, a, s))
    return {
        "indices": ids,
        "waveform": data.waveforms[ids],
        "waveform_reconstruction": rec["waveform"].cpu().numpy(),
        "acg": data.acgs[ids],
        "acg_reconstruction": rec["acg"].cpu().numpy(),
        "stpc": data.stpc[ids],
        "stpc_reconstruction": rec["stpc"].cpu().numpy(),
    }


def publication_feature_slice_data(ae, data, scaler, cfg, *, feature_indices, spec, sagittal_coord_um):
    """Return deterministic mean waveform-feature predictions for one sagittal slice."""
    brain_atlas = AllenAtlas()
    step = float(cfg.diagnostic_voxel_size_um)
    xyz, _, _ = _atlas_slice_voxels(brain_atlas, "sagittal", sagittal_coord_um, step)
    cosmos, beryl = _labels_for_model_xyz(brain_atlas, _canonical_model_xyz(xyz, data, cfg))
    features = _mean_features_at_voxels(ae, scaler, xyz, cosmos, beryl, data, cfg, spec)
    return {
        "xyz_m": xyz,
        "feature_indices": np.asarray(feature_indices, int),
        "features": features[:, np.asarray(feature_indices, int)],
    }


def voxel_ids(xyz_m, voxel_um):
    """``[n, 3]`` integer cube of each position: cubes of ``voxel_um`` centred on its multiples."""
    return np.round(np.asarray(xyz_m, np.float64) * 1e6 / float(voxel_um)).astype(np.int64)


def sample_method_features(ae, data, scaler, cfg, spec, units, n_each, rng, *, chunk=16384):
    """``[len(units), n_each, n_features]`` model-space features one method predicts at ``units``.

    The draws are made at each unit's own position (region, coordinates or molecular context); the
    latents of the decoded baselines are decoded and their features extracted in chunks of
    ``chunk``.
    """
    units = np.asarray(units, int)
    kind = spec["method_kind"]
    if kind == "train_marginal":
        rows = rng.choice(np.flatnonzero(data.split == 0), size=len(units) * int(n_each))
        pred = get_model_space_waveform_features(data, cfg)[rows]
    elif kind == "hierarchical":
        _, rows = spec["readout"].draw(spec["context_model"].weights(units), n_each, rng)
        pred = spec["readout"].features[rows.ravel()]
    else:
        if kind in ("cosmos_gaussian", "beryl_gaussian"):
            sampled = spec["baseline"].sample(units, n_each, rng)
        elif kind == "kde":
            sampled = spec["baseline"].sample(data.xyz_m[units], n_each, rng)
        else:
            raise ValueError(kind)
        pred_z = np.concatenate(sampled, axis=0)
        layout = _decoded_channel_layout(data)
        pred = np.concatenate(
            [
                extract_generated_waveform_features(
                    _decode_waveform_scaled_latents(ae, scaler, pred_z[i:i + chunk], cfg),
                    layout,
                    sampling_rate_hz=cfg.waveform_sampling_rate_hz,
                )[0]
                for i in range(0, len(pred_z), int(chunk))
            ]
        )
    return np.asarray(pred, np.float64).reshape(len(units), int(n_each), -1)


def _kde_logpdf(samples, x, min_bandwidth):
    """Log density at ``x`` of a 1-D Gaussian KDE on ``samples`` (Silverman bandwidth, floored)."""
    samples = samples[np.isfinite(samples)]
    if len(samples) < 2:
        return np.full(len(x), np.nan)
    sd = float(np.std(samples))
    bw = max(1.06 * max(sd, 1e-12) * len(samples) ** -0.2, float(min_bandwidth), 1e-9)
    z = (np.asarray(x, np.float64)[:, None] - samples[None, :]) / bw
    return logsumexp(-0.5 * z * z, axis=1) - np.log(len(samples) * bw * np.sqrt(2.0 * np.pi))


def voxel_conditional_feature_nll(
    ae,
    data,
    scaler,
    cfg,
    *,
    feature_indices,
    methods,
    voxel_um,
    min_units,
    samples_per_test_unit,
    n_seeds=5,
):
    """Held-out NLL of every TEST unit's features under each method's prediction at its voxel.

    TEST units are pooled in cubes of ``voxel_um`` (:func:`voxel_ids`). In every cube holding at
    least ``min_units`` TEST units, a method's predictive draws for those units --
    ``samples_per_test_unit`` each, made at each unit's own position -- form one 1-D Gaussian KDE per
    feature, which scores the observed features of the same units. So a method is rewarded only for
    predicting what is recorded *where* it is recorded. Features are TRAIN-standardized and must
    be continuous. The quantized features (:data:`QUANTIZED_FEATURES`) are dequantized: uniform
    jitter of one grid step is added to the observed values (the same for every method) and to
    each method's draws. The per-unit NLL is averaged over ``n_seeds`` draws.

    Returns:
        dict: ``units`` (scored dataset indices), ``voxels`` (their cube index, ``[n, 3]``),
        ``pids`` and ``nll`` (method name -> ``[n_units, n_features]`` per-unit NLL).
    """
    test = np.flatnonzero(data.split == 2)
    cube = voxel_ids(data.xyz_m[test], voxel_um)
    _, inverse, counts = np.unique(cube, axis=0, return_inverse=True, return_counts=True)
    inverse = inverse.ravel()
    keep = counts[inverse] >= int(min_units)
    units, groups = test[keep], inverse[keep]
    order = np.argsort(groups, kind="stable")
    units, groups = units[order], groups[order]
    bounds = np.flatnonzero(np.diff(np.r_[-1, groups, -1]))

    feature_indices = np.asarray(feature_indices, int)
    if np.any(feature_indices >= len(data.waveform_feature_names) - 1):
        raise ValueError("the voxel-conditional NLL scores continuous features only (not polarity)")
    mu, sd = _feature_eval_transform(data, cfg)
    steps = feature_quantization_steps(data, cfg)
    observed0 = np.asarray(get_model_space_waveform_features(data, cfg)[units], np.float64)
    n_each = int(samples_per_test_unit)
    min_bw = float(cfg.feature_nll_min_bandwidth_fraction)

    out = {}
    for name, spec in methods.items():
        acc = np.zeros((len(units), len(feature_indices)))
        for seed in range(int(n_seeds)):
            rng = np.random.default_rng(10_000 + seed)
            observed = observed0.copy()
            pred = sample_method_features(ae, data, scaler, cfg, spec, units, n_each, rng)
            jitter = np.random.default_rng(20_000 + seed)  # the same observed jitter for every method
            for idx, step in steps.items():
                observed[:, idx] += jitter.uniform(-step / 2, step / 2, len(units))
                pred[:, :, idx] += rng.uniform(-step / 2, step / 2, pred.shape[:2])
            for start, stop in zip(bounds[:-1], bounds[1:]):
                for j, idx in enumerate(feature_indices):
                    p = pred[start:stop, :, idx].ravel()
                    o = observed[start:stop, idx]
                    acc[start:stop, j] -= _kde_logpdf((p - mu[idx]) / sd[idx], (o - mu[idx]) / sd[idx], min_bw)
        out[name] = acc / int(n_seeds)
        print(f"[voxel NLL] {name}: {np.nanmean(out[name]):.4f}")
    print(
        f"[voxel NLL] {len(units)} of {len(test)} TEST units in {len(bounds) - 1} cubes of "
        f"{float(voxel_um):.0f} um with >= {int(min_units)} TEST units; {n_each} draws per unit, "
        f"{int(n_seeds)} seeds"
    )
    return {
        "units": units,
        "voxels": cube[keep][order],
        "pids": np.asarray(data.pids)[units],
        "nll": out,
    }


def probe_clustered_mean_se(values, pids):
    """Mean over units of ``values`` ``[n, ...]`` and its standard error clustered by probe."""
    values = np.asarray(values, np.float64)
    mean = np.nanmean(values, axis=0)
    _, probe = np.unique(np.asarray(pids).astype(str), return_inverse=True)
    resid = np.nan_to_num(values - mean)
    sums = np.zeros((probe.max() + 1,) + values.shape[1:])
    np.add.at(sums, probe.ravel(), resid)
    n = np.sum(np.isfinite(values), axis=0)
    return mean, np.sqrt(np.sum(sums**2, axis=0)) / np.maximum(n, 1)
