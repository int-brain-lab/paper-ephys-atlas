import math
import json
import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from spike_ephys.config import LOCAL_DATA_PATH

from tqdm import tqdm
from one.api import ONE
from pathlib import Path

from iblatlas.genomics import agea
from iblatlas.atlas import AllenAtlas


@torch.no_grad()
def masked_mean_std(x, mask, dims):
    count = mask.sum(dim=dims).clamp(min=1)
    mean = (x * mask).sum(dim=dims) / count
    diff = (
        x - mean[(None,) * len(dims) + (slice(None),)]
        if isinstance(dims, tuple)
        else x - mean.unsqueeze(dims)
    )
    var = ((diff * diff) * mask).sum(dim=dims) / count
    std = var.clamp_min(1e-12).sqrt()
    return mean, std


@torch.no_grad()
def standardize_without_zeros(data, data_mean=None, data_std=None):
    # Get mask of non-zero elements
    mask = (torch.sum(data, dim=2) != 0).unsqueeze(-1).repeat((1, 1, data.shape[2]))

    # Calculate means and stds
    if data_mean is None and data_std is None:
        feature_means, feature_stds = masked_mean_std(data, mask, dims=(0, 1))
        data_mean = feature_means.view(1, 1, -1)
        data_std = feature_stds.view(1, 1, -1).clamp_min(1e-12)

    data_masked = data.clone()
    data_masked = (data_masked - data_mean) / data_std
    data[mask] = data_masked[mask]

    return data, data_mean, data_std


def filter_bad_probes(probe_positions, pids):
    num_zeros_per_probe = np.count_nonzero(probe_positions.sum(axis=2) == 0, axis=1)

    bad_probes = []
    for i in range(num_zeros_per_probe.shape[0]):
        if num_zeros_per_probe[i] > probe_positions.shape[1] // 2:
            bad_probes.append(pids[i])

    return bad_probes


def load_ephys_features(
    path_features=LOCAL_DATA_PATH, filter_filename=None, shift=None
):
    print("Loading ephys features")
    # path_features = Path(path_features)  # parede
    # if not path_features.exists():
    #     one = ONE(base_url="https://alyx.internationalbrainlab.org")
    #     ephy_atlas.data.download_tables(path_features.parent, label=VINTAGE, one=one)

    # brain_atlas = ephys_atlas.anatomy.ClassifierAtlas()

    # path_models = path_features.parents[1].joinpath("models")
    # path_models.mkdir(exist_ok=True)

    # # TODO: Check if strict is necessary here. it is set to False since channel_labels does not exist in df_features
    # df_features = ephys_atlas.data.read_features_from_disk(
    #     path_features, brain_atlas=brain_atlas, strict=False
    # )

    load_path = path_features + "/2025_W27"

    df_features = pd.read_parquet(load_path + "/raw_ephys_features_denoised.pqt")

    # List of features (x_list)
    feature_list = [
        "rms_ap",
        "cor_ratio",
        "rms_lf",
        "psd_delta",
        "psd_theta",
        "psd_alpha",
        "psd_beta",
        "psd_gamma",
        "psd_lfp",
        "rms_lf_csd",
        "psd_delta_csd",
        "psd_theta_csd",
        "psd_alpha_csd",
        "psd_beta_csd",
        "psd_gamma_csd",
        "psd_lfp_csd",
        "alpha_mean",
        "alpha_std",
        "spike_count",
        "peak_time_secs",
        "peak_val",
        "trough_time_secs",
        "trough_val",
        "tip_time_secs",
        "tip_val",
        "recovery_time_secs",
        "depolarisation_slope",
        "repolarisation_slope",
        "recovery_slope",
        "polarity",
    ]

    probe_positions = []
    Y_per_probe = []
    for pid, df_pid in df_features.groupby(level="pid"):
        xyz = np.zeros(
            (384, 3), dtype=np.float32
        )  # assume 384 is the max number of channels

        # Get channel indices
        channel_indices = df_pid.index.get_level_values("channel").to_numpy()

        # Get corresponding xyz positions
        xyz_values = df_pid[["x", "y", "z"]].values

        # Fill in only the existing channels
        xyz[channel_indices] = xyz_values[
            ::-1, :
        ].copy()  # Reversing the probe order to be up -> down

        probe_positions.append(xyz)

        y = np.zeros((384, len(feature_list)), dtype=np.float32)

        # Get the channel indices
        channel_idx = df_pid.index.get_level_values("channel").to_numpy()

        # Stack features into [C_available, F]
        values = np.stack([df_pid[feat].values for feat in feature_list], axis=-1)

        # Fill into correct channel positions
        y[channel_idx] = values
        Y_per_probe.append(
            y[::-1, :].copy()
        )  # Reversing the probe order to be up -> down

    Y = np.stack(Y_per_probe)  # shape: [N, 384, F]
    Y_index = np.stack(probe_positions)  # shape: [N, 384, 3]

    # Get unique pids in order of appearance (or sorted, if needed)
    unique_pids = df_features.index.get_level_values("pid").unique()

    # Filter probes where more than half of the positions are zeros
    bad_probe_filter = filter_bad_probes(Y_index, unique_pids)

    if filter_filename is None:
        filter_pids = []
    else:
        with open(filter_filename, "r") as f:
            filter_pids = json.load(f)

    filter_indices = [
        index
        for index, item in enumerate(unique_pids)
        if (item not in set(filter_pids + bad_probe_filter))
    ]

    n_probes = len(filter_indices)
    if shift is not None:
        shifted_indices = np.roll(filter_indices, shift=int(shift * n_probes))
    else:
        shifted_indices = filter_indices

    train_ind = shifted_indices[: int(0.6 * n_probes)]
    val_ind = shifted_indices[int(0.6 * n_probes) : int(0.8 * n_probes)]
    test_ind = shifted_indices[int(0.8 * n_probes) :]

    return Y, Y_index, train_ind, val_ind, test_ind


def get_gaussian_kernel3d(kernel_size, sigma, device="cpu"):
    """Create a 3D Gaussian kernel."""
    ax = torch.arange(kernel_size, device=device) - kernel_size // 2
    xx, yy, zz = torch.meshgrid(ax, ax, ax, indexing="ij")
    kernel = torch.exp(-(xx**2 + yy**2 + zz**2) / (2.0 * sigma**2))
    kernel /= kernel.sum()
    return kernel


def apply_3d_gaussian_blur(x, kernel_size=5, sigma=1.0):
    """
    x: tensor of shape [C, H, W, F]
    Returns: blurred tensor of same shape
    """
    device = x.device
    with torch.no_grad():
        C = x.shape[0]

        kernel = get_gaussian_kernel3d(kernel_size, sigma, device=device)  # [K, K, K]
        kernel = kernel.view(
            1, 1, kernel_size, kernel_size, kernel_size
        )  # [1, 1, K, K, K]
        kernel = kernel.repeat(C, 1, 1, 1, 1)  # [C, 1, K, K, K]
        kernel = kernel.to(x.dtype)

        x = x.unsqueeze(0)  # [1, C, H, W, F]
        padding = kernel_size // 2
        blurred = F.conv3d(x, kernel, padding=padding, groups=C)  # [1, C, H, W, F]
    return blurred.squeeze(0)  # [C, H, W, F]


def load_agea_features(probe_positions, blur_features, device):
    n_pca_components = 275

    _, gene_vols, atlas = agea.load(label="processed")

    if blur_features:
        gene_vols = (
            apply_3d_gaussian_blur(
                torch.tensor(gene_vols, device=device), kernel_size=15, sigma=3
            )
            .cpu()
            .numpy()
        )

    size_x, size_z, size_y = gene_vols.shape[1:]

    xgenes = gene_vols.reshape(gene_vols.shape[0], -1).T.astype(np.float32)
    scaler = StandardScaler().fit(xgenes)
    xgenes = scaler.transform(xgenes)
    pca = PCA(n_components=n_pca_components).fit(xgenes)
    X_pca = pca.transform(xgenes)
    X_pca = X_pca.reshape(size_x, size_z, size_y, n_pca_components)

    agea_vol_pca = torch.tensor(np.moveaxis(X_pca, -1, 0))
    agea_features = extract_features_at_indices_per_probe(
        agea_vol_pca,
        probe_positions,
        atlas.bc,
        scale=1,
        device=device,
        interpolate=False,
    )

    return agea_features


def load_merfish_features(Y_index, blur_features, device):
    LEVEL = "subclass"
    path = AllenAtlas._get_cache_dir().joinpath("merfish")
    volumes = torch.tensor(np.load(path.joinpath(f"merfish_{LEVEL}.npy")))
    ba = AllenAtlas()

    if blur_features:
        volumes = apply_3d_gaussian_blur(volumes, kernel_size=9, sigma=3.0)

    merfish_features = extract_features_at_indices_per_probe(
        volumes, Y_index, ba.bc, scale=8
    )

    return merfish_features.to(device)


def extract_features_at_indices_per_probe(
    volumes, coords, bc, scale=8, device="cpu", interpolate=False
):
    """
    Extract features from volumes at given coordinates.

    Args:
        volumes: torch.Tensor of shape [F, X, Z, Y]
        coords: torch.Tensor of shape [N, C, 3]
        bc: brain coordinate converter (has xyz2i method)
        scale: scale factor for atlas resolution
        device: torch device

    Returns:
        Tensor of shape [N, C, F] with feature values
    """
    N, C, _ = coords.shape
    F = volumes.shape[0]
    X_model = torch.zeros((N, C, F), device=device)

    if interpolate:
        # Precompute the 3×3×3 neighborhood but keep only radius<=1 (face neighbors + center)
        neighbor_offsets = [
            (dx, dy, dz)
            for dx in np.arange(-1, 2).tolist()
            for dy in np.arange(-1, 2).tolist()
            for dz in np.arange(-1, 2).tolist()
        ]

    for i in tqdm(range(N)):
        for j in range(C):
            try:
                x, y, z = coords[i, j].tolist()
                xi, yi, zi = bc.xyz2i((x, y, z))
                if interpolate:
                    num = torch.zeros(F, dtype=volumes.dtype)
                    denom = 0.0

                    for dx, dy, dz in neighbor_offsets:
                        nx = xi + dx
                        ny = yi + dy
                        nz = zi + dz

                        # Skip out of bound neighbors
                        if (
                            nx < 0
                            or ny < 0
                            or nz < 0
                            or nx >= len(bc.xscale)
                            or ny >= len(bc.yscale)
                            or nz >= len(bc.zscale)
                        ):
                            continue

                        xn_m, yn_m, zn_m = bc.i2xyz((nx, ny, nz))  # meters

                        d_m = math.sqrt(
                            (x - xn_m) ** 2 + (y - yn_m) ** 2 + (z - zn_m) ** 2
                        )
                        w = 1.0 / (d_m + 1e-9)  # IDW in meters

                        num += w * volumes[:, nx, nz, ny]
                        denom += w

                    if denom > 0.0:
                        X_model[i, j] = num / denom
                    else:
                        # Fallback to NN if no valid neighbors contributed
                        X_model[i, j] = volumes[:, xi, zi, yi]
                else:
                    X_model[i, j] = volumes[
                        :,
                        int(round(xi / scale)),
                        int(round(zi / scale)),
                        int(round(yi / scale)),
                    ]
            except Exception as e:
                print(e)
                X_model[i, j] = torch.nan

    return X_model
