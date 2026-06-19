import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import TensorDataset, DataLoader

import numpy as np
import pandas as pd

from tqdm import tqdm

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from one.api import ONE
from pathlib import Path


from spike_ephys.config import LOCAL_DATA_PATH, BAD_INSERTION_LIST_PATH

from iblatlas.genomics import agea

import matplotlib.pyplot as plt

from spike_ephys.utils.encoding_utils import (
    extract_features_at_indices_per_probe,
    standardize_without_zeros,
    apply_3d_gaussian_blur,
    filter_bad_probes,
)


# ====================================
# GeneToEphys class + simulator
# ====================================
class SinusoidalChannelPosEncoding(nn.Module):
    def __init__(self, C, d_model):
        super().__init__()
        pe = torch.zeros(C, d_model)
        position = torch.arange(0, C, dtype=torch.float32).unsqueeze(1)  # [C,1]
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)  # [C, d_model]

    def forward(self, B):
        return self.pe.unsqueeze(0).expand(B, -1, -1)  # [B, C, d_model]


class GeneToEphysEncoder(nn.Module):
    """
    Encoder:   X (B,C,275) -> per-channel latent (mu, logvar) of size latent_dim
    Decoder:   Z (B,C,latent_dim) -> X_hat (B,C,275)
    Ephys readout: use encoder's mu as the bottleneck prediction (shape [B,C,latent_dim])
    """

    def __init__(
        self,
        input_dim=275,
        latent_dim=30,
        hidden=256,
        nhead=8,
        nlayers_enc=4,
        dropout=0.1,
        max_channels=384,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden = hidden

        # Encoder: channel-wise embedding + transformer over channels
        self.enc_embed = nn.Sequential(
            nn.Linear(input_dim, hidden), nn.GELU(), nn.Linear(hidden, hidden)
        )
        self.pos_enc = SinusoidalChannelPosEncoding(max_channels, hidden)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=nhead,
            dim_feedforward=4 * hidden,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=nlayers_enc)

        # Optional small layernorms help stability
        self.norm_enc = nn.LayerNorm(hidden)

        # Head to latent per channel
        self.pred_head = nn.Linear(hidden, latent_dim)

    def forward(self, x):
        """
        x: [B,C,275] -> z (all [B,C,latent_dim])
        """
        B, C, _ = x.shape
        h = self.enc_embed(x)  # [B,C,H]
        h = h + self.pos_enc(B)[:, :C, :]  # [B,C,H]
        h = self.encoder(h)  # [B,C,H]
        h = self.norm_enc(h)
        z = self.pred_head(h)  # [B,C,latent_dim]
        return z


def agea_encoder_train(
    model,
    train_loader,  # yields (x_gene, y_ephys)
    val_loader,  # yields (x_gene, y_ephys)
    epochs=50,
    lr=1e-3,
    weight_decay=1e-5,
    device=torch.device("cpu"),
    patience=10,
    delta=1e-4,
    model_path="gene_ephys_tvae.pth",
    early_stop=True,
):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    if early_stop:
        print("Early stopping enabled.")
        best_val = float("inf")
        best_state = None
        no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        sup_loss = []
        for x_sup, y_sup in train_loader:
            x_sup = x_sup.float().to(device)  # [B,C,275]
            y_sup = y_sup.float().to(device)  # [B,C,latent_dim]

            opt.zero_grad()
            z = model(x_sup)
            loss = F.mse_loss(z, y_sup)
            sup_loss.append(loss.item())
            loss.backward()
            opt.step()

        if early_stop:
            model.eval()
            val_sup = []
            with torch.no_grad():
                for x, y in val_loader:
                    x = x.float().to(device)
                    y = y.float().to(device)
                    z = model(x)
                    loss = F.mse_loss(z, y)
                    val_sup.append(loss.item())
            cur_val = float(
                np.mean(val_sup)
            )  # Use just the supervised loss for validation

        # --- logging (train) ---
        print(
            f"Epoch {epoch} | Train sup={np.mean(sup_loss):.6f}"  # | Val sup={cur_val:.6f}"
        )

        if early_stop:

            # --- early stopping ---
            if cur_val < best_val - delta:
                best_val = cur_val
                best_state = {k: v.cpu() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

    if early_stop and best_state is not None:
        model.load_state_dict(best_state)
        torch.save(model.state_dict(), model_path)
        print(f"Best model saved to {model_path}")

    return model


# ====================================
# Simulator functions
# ====================================
def simulate_probe_insertions_model_based(
    model,
    agea_mean,  # [1, 1, F_agea]  (for inference standardization)
    agea_std,  # [1, 1, F_agea]
    agea_vol_pca,
    atlas,
    num_insertions=1,
    z_spacing_um=20,
    xy_spacing_um=16,
    init_pos_um_range=((-3500, 3500), (-7500, 3500), (-3000, 0)),  # (x,y,z) in µm
    device="cpu",
    batch_size=32,
):
    """
    Simulates Neuropixels insertions, extracts AGEA features along the probes, and
    maps them to ephys features via the Gene→Ephys encoder.
    Returns:
      probe_positions_all: [N_ins, 384, 3] (µm)
      probe_features_all:  [N_ins, 384, D_ephys] (CPU)
    """
    num_channels = 384

    # Generate world-space probe positions (µm), then convert to meters for the pipeline
    probe_positions_all = []
    print("simulating probes...")
    for _ in tqdm(range(num_insertions)):
        pos_mm = generate_neuropixels_trajectory(
            num_channels=num_channels,
            z_spacing_um=z_spacing_um,
            xy_spacing_um=xy_spacing_um,
            device="cpu",
        )  # [384,3] in mm
        pos_um = pos_mm * 1e3  # mm → µm

        # Sample an initial anchor in µm
        init_anchor = torch.tensor(
            [
                torch.empty((), device="cpu").uniform_(*init_pos_um_range[0]),
                torch.empty((), device="cpu").uniform_(*init_pos_um_range[1]),
                torch.empty((), device="cpu").uniform_(*init_pos_um_range[2]),
            ],
            device="cpu",
        )

        pos_world_um = pos_um + init_anchor  # [384,3] in µm
        probe_positions_all.append(pos_world_um)

    probe_positions_all = torch.stack(
        probe_positions_all, dim=0
    )  # [N_ins, 384, 3] in µm

    # xyz (meters) → AGEA → ephys via the modular pipeline
    probe_positions_m = probe_positions_all * 1e-6  # µm → m
    probe_features_all = xyz_to_ephys(
        probe_positions_m=probe_positions_m.to(torch.float32),
        model=model,
        agea_mean=agea_mean,
        agea_std=agea_std,
        agea_vol_pca=agea_vol_pca,
        atlas_bc=atlas.bc,
        batch_size=batch_size,
        device=device,
        scale=1,
    )  # [N_ins, 384, D_ephys] on CPU

    return probe_positions_all.cpu(), probe_features_all.cpu()


@torch.no_grad()
def generate_neuropixels_trajectory(
    num_channels=384,
    z_spacing_um=20,
    xy_spacing_um=32,
    device="cpu",
    max_tilt_from_vertical_deg=30.0,
    bend_max_um=100.0,  # max lateral bend at the base (um), monotonic (no waves)
    anchor_at_tip=True,  # keep tip near origin in local coords before rotation
):
    """
    Generate a Neuropixels 1.0 site layout along a nearly-vertical random trajectory,
    with small random tilt and a monotonic one-way curvature.

    Returns positions in millimeters, shape [num_channels, 3].
    """
    assert num_channels % 2 == 0, "num_channels must be even (two sites per row)."
    num_rows = num_channels // 2

    # ---- unit conversion (um -> mm) ----
    xy_pitch_mm = xy_spacing_um / 1e3
    z_pitch_mm = z_spacing_um / 1e3
    bend_max_mm = bend_max_um / 1e3 if np.random.rand() > 0.5 else 0

    # ---- 1) Local (unrotated) NP1.0 staggered layout along -Z ----
    # Two sites per row, x pattern alternates every row; y=0 locally.
    patterns_even = torch.tensor([-0.75, 0.25], device=device, dtype=torch.float32)
    patterns_odd = torch.tensor([-0.25, 0.75], device=device, dtype=torch.float32)

    rows = torch.arange(num_rows, device=device, dtype=torch.float32)  # 0..num_rows-1
    z_rows = -rows * z_pitch_mm  # tip at row 0, going down
    half_pitch = xy_pitch_mm / 2.0

    x_list, y_list, z_list = [], [], []
    for i in range(num_rows):
        patt = patterns_even if (i % 2 == 0) else patterns_odd
        x_offsets = patt * half_pitch  # [2]
        y_offsets = torch.zeros_like(x_offsets)  # [2]
        z_offsets = torch.full_like(x_offsets, z_rows[i])
        x_list.append(x_offsets)
        y_list.append(y_offsets)
        z_list.append(z_offsets)

    x = torch.stack(x_list).reshape(-1)
    y = torch.stack(y_list).reshape(-1)
    z = torch.stack(z_list).reshape(-1)
    P = torch.stack([x, y, z], dim=1)  # [C,3], local coords (mm)

    # Optionally anchor tip near origin before rotation (helps intuition)
    if anchor_at_tip:
        tip = P[0].clone()
        P = P - tip

    # ---- 2) Choose a near-vertical target axis u with uniform azimuth ----
    theta_max = math.radians(max_tilt_from_vertical_deg)
    # sample tilt magnitude in [0, theta_max] and azimuth uniformly in [0, 2π)
    theta = torch.rand((), device=device) * theta_max
    phi = torch.rand((), device=device) * (2 * math.pi)

    # Desired axis (pointing mostly downwards)
    u = torch.tensor(
        [
            torch.sin(theta) * torch.cos(phi),
            torch.sin(theta) * torch.sin(phi),
            -torch.cos(theta),
        ],
        device=device,
        dtype=torch.float32,
    )  # [3]

    # ---- 3) Build rotation R that maps ez_minus=[0,0,-1] -> u (Rodrigues) ----
    ez_minus = torch.tensor([0.0, 0.0, -1.0], device=device, dtype=torch.float32)
    # rotation axis k = ez_minus x u (already perpendicular to both)
    k = torch.cross(ez_minus, u)
    k_norm = torch.linalg.norm(k)
    if k_norm < 1e-12:
        # already aligned (theta≈0), use identity
        R = torch.eye(3, device=device, dtype=torch.float32)
    else:
        k = k / k_norm
        # rotation angle = arccos(ez_minus · u)
        ang = torch.acos(torch.clamp(torch.dot(ez_minus, u), -1.0, 1.0))
        K = torch.tensor(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            device=device,
            dtype=torch.float32,
        )
        I = torch.eye(3, device=device, dtype=torch.float32)
        R = I + torch.sin(ang) * K + (1 - torch.cos(ang)) * (K @ K)

    # ---- 4) Apply rotation to the whole probe (rigid) ----
    P_rot = (R @ P.T).T  # [C,3]

    # ---- 5) Add monotonic one-way curvature orthogonal to the axis u ----
    # Build an orthonormal basis {v, w, u}; choose random lateral direction v_psi.
    # v0 = any unit not parallel to u
    v0 = torch.tensor([1.0, 0.0, 0.0], device=device)
    if torch.abs(torch.dot(v0, u)) > 0.9:
        v0 = torch.tensor([0.0, 1.0, 0.0], device=device)
    v = v0 - torch.dot(v0, u) * u
    v = v / torch.linalg.norm(v)
    w = torch.cross(u, v)
    w = w / torch.linalg.norm(w)

    psi = torch.rand((), device=device) * (
        2 * math.pi
    )  # random bending azimuth around u
    v_psi = torch.cos(psi) * v + torch.sin(psi) * w  # unit, ⟂ u

    # s \in [0,1] along depth from tip (0) to base (1), computed from z-order in P_rot
    # Use the ordering of rows we created: channels are [row0:2, row1:2, ...]
    row_ids = torch.arange(
        num_rows, device=device, dtype=torch.float32
    ).repeat_interleave(2)
    s = row_ids / (num_rows - 1 + 1e-9)  # [C] monotonic non-decreasing

    # Quadratic bend profile: displacement magnitude grows like s^2 (no waves)
    bend_mag = bend_max_mm * (s**2)  # [C]
    bend = bend_mag.unsqueeze(1) * v_psi.unsqueeze(0)  # [C,3], ⟂ u

    P_curve = P_rot + bend

    return P_curve  # [num_channels, 3] in mm


@torch.no_grad()
def jitter_probes_with_roll(
    positions,  # [N, C, 3]
    offset_mean=0.0,
    offset_std=1e-4,  # meters
    offset_clip=2.5e-4,
    roll_std_deg=10.0,
    roll_max_deg=30.0,
    anchor="centroid",  # "centroid" | "tip" | "base" | int
    allow_z_translation=True,
    brain_bounds=None,  # ((x_low,x_high),(y_low,y_high),(z_low,z_high)) or None
):
    """
    Apply a single rigid transform per probe:
      p' = Rz(theta) @ (p - anchor3D) + anchor3D + t

    If brain_bounds is provided and ANY channel leaves the bounds,
    the entire probe is replaced with zeros [C,3]. No retries.

    Returns: [N, C, 3]
    """
    assert (
        positions.ndim == 3 and positions.size(-1) == 3
    ), "positions must be [N, C, 3]"
    N, C, _ = positions.shape
    device = positions.device
    dtype = positions.dtype

    # ---- choose 3D rotation anchor per probe (fixed) ----
    if anchor == "centroid":
        anchor3d = positions.mean(dim=1)  # [N,3]
    elif anchor in ("tip", "base"):
        anchor3d = positions[:, 0, :]  # [N,3]
    elif isinstance(anchor, int):
        idx = max(0, min(C - 1, anchor))
        anchor3d = positions[:, idx, :]  # [N,3]
    else:
        raise ValueError("anchor must be 'centroid', 'tip'/'base', or an int index")
    A = anchor3d.unsqueeze(1)  # [N,1,3]

    # ---- per-probe translation ----
    offsets = torch.randn(N, 3, device=device, dtype=dtype) * offset_std + offset_mean
    offsets = torch.clamp(offsets, -offset_clip, offset_clip)
    if not allow_z_translation:
        offsets[:, 2] = 0.0
    t = offsets.unsqueeze(1)  # [N,1,3]

    # ---- per-probe roll (z-axis) ----
    angles_deg = torch.randn(N, device=device, dtype=dtype) * roll_std_deg
    angles_deg = angles_deg.clamp(min=-roll_max_deg, max=roll_max_deg)
    theta = angles_deg * (math.pi / 180.0)
    c = torch.cos(theta)
    s = torch.sin(theta)

    R = torch.zeros(N, 3, 3, device=device, dtype=dtype)
    R[:, 0, 0] = c
    R[:, 0, 1] = -s
    R[:, 1, 0] = s
    R[:, 1, 1] = c
    R[:, 2, 2] = 1.0  # [N,3,3]

    # ---- transform once ----
    centered = positions - A  # [N,C,3]
    rotated = torch.einsum("nij,ncj->nci", R, centered)  # [N,C,3]
    out = rotated + A + t  # [N,C,3]

    # ---- bounds check → zero out offending probes ----
    if brain_bounds is not None:
        (x_low, x_high), (y_low, y_high), (z_low, z_high) = brain_bounds
        lows = torch.tensor([x_low, y_low, z_low], device=device, dtype=dtype)
        highs = torch.tensor([x_high, y_high, z_high], device=device, dtype=dtype)

        min_xyz = out.amin(dim=1)  # [N,3]
        max_xyz = out.amax(dim=1)  # [N,3]
        ok = ((min_xyz >= lows) & (max_xyz <= highs)).all(dim=1)  # [N] bool

        # zero entire probe where out-of-bounds
        out[~ok] = 0.0

    return out


@torch.no_grad()
def xyz_to_ephys(
    probe_positions_m: torch.Tensor,  # [N, C, 3] in meters
    model: torch.nn.Module,  # trained GeneToEphysEncoder
    agea_mean: torch.Tensor,  # [1, 1, F_agea]
    agea_std: torch.Tensor,  # [1, 1, F_agea]
    agea_vol_pca: torch.Tensor,  # [F_agea, X, Z, Y]
    atlas_bc,  # atlas.bc
    batch_size: int = 32,
    device: str | torch.device = "cpu",
    scale: int = 1,
    interpolate: bool = False,
) -> torch.Tensor:
    """
    Full pipeline: xyz (m) → AGEA features → ephys features.

    Returns:
      probe_ephys: [N, C, D_ephys] (CPU)
    """
    agea_feats = xyz_to_agea_features(
        probe_positions_m=probe_positions_m,
        agea_vol_pca=agea_vol_pca,
        atlas_bc=atlas_bc,
        scale=scale,
        device=device,
        interpolate=interpolate,
    )  # [N, C, F_agea]

    probe_ephys = agea_to_ephys(
        agea_features=agea_feats,
        model=model,
        agea_mean=agea_mean,
        agea_std=agea_std,
        batch_size=batch_size,
        device=device,
    )  # [N, C, D_ephys]

    return probe_ephys


@torch.no_grad()
def xyz_to_agea_features(
    probe_positions_m: torch.Tensor,
    agea_vol_pca: torch.Tensor,
    atlas_bc,
    scale: int = 1,
    device: str | torch.device = "cpu",
    interpolate: bool = False,
) -> torch.Tensor:
    """
    Convert world coordinates to AGEA features per probe.

    Args
      probe_positions_m: [N, C, 3] positions in meters
      agea_vol_pca:      [F, X, Z, Y] AGEA features volume (torch tensor, CPU is fine)
      atlas_bc:          brain coordinates object (atlas.bc) used by your extractor
      scale:             passthrough for your extractor
      device:            CPU/GPU for the extraction kernel if it uses torch ops

    Returns
      probe_atlas_features_all: [N, C, F] torch.FloatTensor
    """
    # Your extractor expects meters; we forward directly.
    feats = extract_features_at_indices_per_probe(
        agea_vol_pca,  # (CPU tensor okay)
        probe_positions_m,  # [N, C, 3] in meters
        atlas_bc,
        scale=scale,
        device=device,
        interpolate=interpolate,
    )
    return feats  # [N, C, F]


@torch.no_grad()
def agea_to_ephys(
    agea_features: torch.Tensor,
    model: torch.nn.Module,
    agea_mean: torch.Tensor,
    agea_std: torch.Tensor,
    batch_size: int = 32,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """
    Map AGEA features to ephys features using your trained model.

    Args
      agea_features: [N, C, F_agea] (torch tensor, any device)
      model:         GeneToEphysEncoder or compatible nn.Module
      agea_mean:     [1, 1, F_agea] mean used to standardize AGEA inputs
      agea_std:      [1, 1, F_agea] std used to standardize AGEA inputs
      batch_size:    inference batch size
      device:        model/device to run on

    Returns
      ephys_pred:    [N, C, D_ephys] (on CPU)
    """
    model = model.to(device).eval()

    # Ensure shapes broadcast nicely
    X = (agea_features.to(device) - agea_mean.to(device)) / agea_std.to(device)

    ds = TensorDataset(X)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False)

    outs = []
    for (xb,) in dl:
        pred = model(xb)  # [B, C, D_ephys]
        outs.append(pred)
    return torch.cat(outs, dim=0)  # [N, C, D_ephys]


def main():
    # ------------------------------------------------------------------------------------------------
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    filter_filename = BAD_INSERTION_LIST_PATH
    blur_features = False

    print("Loading data...")
    # Load ephys data
    VINTAGE = "2025_W27"
    #############################
    # han: I changed this part!!!!
    path_features = LOCAL_DATA_PATH

    path_models = Path(path_features).joinpath("encoding_models")
    path_models.mkdir(exist_ok=True)

    load_path = path_features + "/2025_W27"

    df_features = pd.read_parquet(load_path + "/raw_ephys_features_denoised.pqt")
    channel_df_path = load_path + "/channels.pqt"
    df_features = df_features.merge(
        pd.read_parquet(channel_df_path),
        how="inner",
        right_index=True,
        left_index=True,
    )
    #############################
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
    X_per_probe = []
    for pid, df_pid in df_features.groupby(level="pid"):
        xyz = np.zeros(
            (384, 3), dtype=np.float32
        )  # assume 384 is the max number of channels
        xyz_target = np.zeros(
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

        x = np.zeros((384, len(feature_list)), dtype=np.float32)

        # Get the channel indices
        channel_idx = df_pid.index.get_level_values("channel").to_numpy()

        # Stack features into [C_available, F]
        values = np.stack([df_pid[feat].values for feat in feature_list], axis=-1)

        # Fill into correct channel positions
        x[channel_idx] = values
        X_per_probe.append(
            x[::-1, :].copy()
        )  # Reversing the probe order to be up -> down

    ephys_features = np.stack(X_per_probe)  # shape: [N, 384, F]
    probe_positions = np.stack(probe_positions)  # shape: [N, 384, 3]

    # Get unique pids in order of appearance (or sorted, if needed)
    unique_pids = df_features.index.get_level_values("pid").unique()

    # Filter probes where more than half of the positions are zeros
    bad_probe_filter = filter_bad_probes(probe_positions, unique_pids)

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

    train_ind = filter_indices[: int(0.6 * len(filter_indices))]
    val_ind = filter_indices[
        int(0.6 * len(filter_indices)) : int(0.8 * len(filter_indices))
    ]
    test_ind = filter_indices[int(0.8 * len(filter_indices)) :]

    # Load agea data
    df_genes, gene_vols, atlas = agea.load(label="processed")

    n_pca_components = 275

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

    # Split to train-val-test sets
    agea_train = agea_features[train_ind]
    agea_val = agea_features[val_ind]
    agea_test = agea_features[test_ind]

    ephys_train = torch.tensor(ephys_features[train_ind])
    ephys_val = torch.tensor(ephys_features[val_ind])
    ephys_test = torch.tensor(ephys_features[test_ind])

    # Standardize X
    ephys_train, train_mean, train_std = standardize_without_zeros(ephys_train)
    ephys_val, _, _ = standardize_without_zeros(ephys_val, train_mean, train_std)
    # ephys_test, _, _ = standardize_without_zeros(ephys_test, train_mean, train_std)

    # Standardize AGEA features
    agea_train, agea_mean, agea_std = standardize_without_zeros(agea_train)
    agea_val, _, _ = standardize_without_zeros(agea_val, agea_mean, agea_std)
    agea_test, _, _ = standardize_without_zeros(agea_test, agea_mean, agea_std)
    # import pdb

    # pdb.set_trace()

    train_loader = DataLoader(
        TensorDataset(agea_train, ephys_train), batch_size=32, shuffle=True
    )
    val_loader = DataLoader(
        TensorDataset(agea_val, ephys_val), batch_size=32, shuffle=True
    )
    test_loader = DataLoader(
        TensorDataset(agea_test, ephys_test), batch_size=1, shuffle=False
    )

    print("Training agea->ephys model")
    agea_to_ephys_model = GeneToEphysEncoder(
        input_dim=agea_train.shape[-1],
        latent_dim=ephys_train.shape[-1],
        hidden=256,
        nhead=4,
        nlayers_enc=2,
        dropout=0.0,
        max_channels=384,
    ).to(device)

    # Train the model
    agea_to_ephys_model = agea_encoder_train(
        agea_to_ephys_model,
        train_loader,
        val_loader,
        epochs=100,
        lr=1e-3,
        weight_decay=1e-4,
        device=device,
        patience=10,
        delta=1e-4,
        model_path="gene2ephys_model.pth",
    )

    # Quick R^2 report on the held-out split
    with torch.no_grad():
        ephys_pred = train_std * agea_to_ephys_model(agea_test).cpu() + train_mean

    r2_list = []
    for i in range(ephys_pred.shape[2]):
        ss_res = torch.sum((ephys_test[:, :, i] - ephys_pred[:, :, i]) ** 2)
        ss_tot = torch.sum((ephys_test[:, :, i] - torch.mean(ephys_test[:, :, i])) ** 2)
        r2_list.append((1 - ss_res / ss_tot).item())
    print(f"R² per feature: {r2_list}")

    # Save R² list to a text file
    with open("r2_per_feature.txt", "w") as f:
        for r2 in r2_list:
            f.write(f"{r2}\n")
    print("Simulating probes")
    sim_positions, ephys_features = simulate_probe_insertions_model_based(
        agea_to_ephys_model,
        agea_mean,
        agea_std,
        agea_vol_pca,
        atlas,
        num_insertions=100,
        z_spacing_um=20,
        xy_spacing_um=0,
        device=device,
    )

    sim_positions = sim_positions * 1e-6  # to meters

    print("Simulating target probes")
    simulated_targets = jitter_probes_with_roll(
        sim_positions,
        offset_mean=0,
        offset_std=3e-4,
        offset_clip=1e-3,
        roll_std_deg=20.0,
        roll_max_deg=60.0,
        anchor="centroid",
        brain_bounds=(
            (atlas.bc.xlim[0], atlas.bc.xlim[1]),
            (atlas.bc.ylim[1], atlas.bc.ylim[0]),
            (atlas.bc.zlim[1], atlas.bc.zlim[0]),
        ),
    )

    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 2, figsize=[10, 5])
    axs[0].hist(
        ephys_test.detach().cpu().flatten(), bins=np.linspace(-5, 5, 25), alpha=0.6
    )
    axs[1].hist(
        ephys_features.detach().cpu().flatten(), bins=np.linspace(-5, 5, 25), alpha=0.6
    )
    plt.savefig("ephys_test_hist.png")

    print("Saving the results")
    torch.save(
        {
            "sim_positions_m": sim_positions,
            "simulated_targets_m": simulated_targets,
            "ephys_features": ephys_features,
        },
        f"simulated_probes_{VINTAGE}.pth",
    )


if __name__ == "__main__":
    main()
