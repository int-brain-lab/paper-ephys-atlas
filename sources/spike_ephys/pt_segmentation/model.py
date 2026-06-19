"""
Point Transformer for neuron-level brain region segmentation.

Architecture follows the POSTECH-CVLab reference implementation
(Zhao et al., ICCV 2021 – arXiv:2012.09164) with pure-PyTorch
replacements for the CUDA pointops library.

Input per probe:
    p  : (N, 3)    – XYZ in mm (Allen CCF)
    wvf: (N, 128)  – single-channel waveform (peak-aligned, normalised)
    acg: (N, 10, 100)  – 3D ACG second half (log-scale)
    channel_features: (N, F)  – optional per-channel voltage features
        (looked up at each neuron's peak channel; the same feature set
        used by spike_ephys.classifier.predictor.Predictor — see
        ephys_atlas.features.voltage_features_set)

Output:
    logits: (N, n_classes)  – per-neuron Cosmos region logits
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path


def _gn(num_channels: int) -> nn.GroupNorm:
    """GroupNorm replacement for BatchNorm — no running stats, identical
    train/eval behaviour, stable on variable-size point clouds."""
    for g in [8, 4, 2, 1]:
        if num_channels % g == 0:
            return nn.GroupNorm(g, num_channels)
    return nn.GroupNorm(1, num_channels)

# ─────────────────────────────────────────────────────────────────────────────
# Pure-PyTorch point-cloud ops (replacing pointops_cuda)
# ─────────────────────────────────────────────────────────────────────────────

def furthest_point_sample(xyz: torch.Tensor, n_samples: int) -> torch.Tensor:
    """
    Farthest point sampling.
    xyz      : (N, 3)
    returns  : (n_samples,) long indices
    """
    N = xyz.shape[0]
    n_samples = min(n_samples, N)
    device = xyz.device
    selected = torch.zeros(n_samples, dtype=torch.long, device=device)
    dists = torch.full((N,), float('inf'), dtype=xyz.dtype, device=device)
    farthest = torch.randint(0, N, (1,), device=device).item()
    for i in range(n_samples):
        selected[i] = farthest
        d = ((xyz - xyz[farthest]) ** 2).sum(-1)
        dists = torch.minimum(dists, d)
        farthest = int(dists.argmax().item())
    return selected


def knn_query(nsample: int, xyz: torch.Tensor,
              new_xyz: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    K-nearest-neighbour query.
    xyz      : (N, 3)  – source points
    new_xyz  : (M, 3)  – query points
    returns  : idx (M, nsample), dist (M, nsample)
    """
    dists = torch.cdist(new_xyz, xyz)          # (M, N)
    k = max(1, min(nsample, xyz.shape[0]))
    dist, idx = dists.topk(k, dim=-1, largest=False)
    return idx, dist


def query_and_group(nsample: int, xyz: torch.Tensor, new_xyz: torch.Tensor,
                    feat: torch.Tensor, use_xyz: bool = True) -> torch.Tensor:
    """
    For each query point, gather k nearest neighbours with relative coords.
    xyz     : (N, 3)
    new_xyz : (M, 3)
    feat    : (N, C)
    returns : (M, nsample, 3+C) if use_xyz else (M, nsample, C)
    """
    idx, _ = knn_query(nsample, xyz, new_xyz)          # (M, k)
    grouped_xyz = xyz[idx]                              # (M, k, 3)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(1)   # relative positions
    grouped_feat = feat[idx]                            # (M, k, C)
    if use_xyz:
        return torch.cat([grouped_xyz, grouped_feat], dim=-1)
    return grouped_feat


def interpolation(xyz: torch.Tensor, new_xyz: torch.Tensor,
                  feat: torch.Tensor, k: int = 3) -> torch.Tensor:
    """
    Inverse-distance-weighted interpolation from sparse to dense set.
    xyz     : (M, 3)  – sparse
    new_xyz : (N, 3)  – dense
    feat    : (M, C)
    returns : (N, C)
    """
    idx, dist = knn_query(k, xyz, new_xyz)             # (N, k)
    weight = 1.0 / (dist + 1e-8)                       # (N, k)
    weight = weight / weight.sum(dim=-1, keepdim=True)
    return (feat[idx] * weight.unsqueeze(-1)).sum(dim=1)


# ─────────────────────────────────────────────────────────────────────────────
# Feature encoders
# ─────────────────────────────────────────────────────────────────────────────

class WvfEncoder(nn.Module):
    """MLP encoder for single-channel waveforms.  Input (N, 128) → (N, out_dim)."""
    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(128, 600),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(600, 300),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(300, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (N, out_dim)


class MultichannelWvfEncoder(nn.Module):
    """Multichannel waveform encoder adapted from dartsort's BaseMultichannelDenoiser
    (cwindolf/dartsort: _multichan_denoiser_kit.py + util/nn_util.get_waveform_mlp).

    Ideas carried over:
      - Per-spike max-abs rescaling for amplitude invariance (scaling="max").
      - Channel mask concatenated as an extra "time sample" so the network sees
        which channels are padded/invalid (separated_mask_input=True).
      - Optional 1x1 full-height conv that mixes time samples independently per
        channel before the MLP (initial_conv_fullheight=True).
      - Flatten (T[+1], C) → MLP → embedding.

    Input:
      wvf  : (N, T, C)   multichannel waveform (default T=128 samples, C=40 ch)
      mask : (N, C)      float in {0,1}; 1=valid channel, 0=padded. None → all 1s.
    Output:
      (N, out_dim)
    """
    def __init__(self, out_dim: int = 32,
                 wvf_T: int = 128, n_channels: int = 40,
                 hidden_dims: tuple[int, ...] = (1024, 512),
                 use_mask: bool = True, initial_conv: bool = False,
                 scaling: str = "max", dropout: float = 0.1):
        super().__init__()
        self.wvf_T = wvf_T
        self.n_channels = n_channels
        self.use_mask = use_mask
        self.scaling = scaling

        if initial_conv:
            # Conv1d(in=T, out=T, kernel=1) on (N, T, C) mixes time samples
            # independently at each channel — dartsort's initial_conv_fullheight.
            self.init_conv = nn.Sequential(
                nn.Conv1d(wvf_T, wvf_T, kernel_size=1),
                _gn(wvf_T),
                nn.ReLU(inplace=True),
            )
        else:
            self.init_conv = None

        T_eff = wvf_T + (1 if use_mask else 0)
        in_dim = n_channels * T_eff
        dims = [in_dim, *hidden_dims]
        layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.GELU(), nn.Dropout(dropout)]
        layers += [nn.Linear(dims[-1], out_dim)]
        self.mlp = nn.Sequential(*layers)

    def forward(self, wvf: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        """wvf: (N, T, C)  mask: (N, C) or None  →  (N, out_dim)"""
        if wvf.dim() != 3:
            raise ValueError(f"MultichannelWvfEncoder expects (N, T, C); got {tuple(wvf.shape)}")
        N, T, C = wvf.shape

        if self.scaling == "max":
            scale = wvf.abs().amax(dim=(1, 2), keepdim=True).clamp_min(1e-6)
            wvf = wvf / scale

        if self.init_conv is not None:
            wvf = self.init_conv(wvf)   # (N, T, C) → (N, T, C)

        if self.use_mask:
            if mask is None:
                mask = torch.ones(N, C, device=wvf.device, dtype=wvf.dtype)
            wvf = torch.cat([wvf, mask.to(wvf.dtype).unsqueeze(1)], dim=1)  # (N, T+1, C)

        return self.mlp(wvf.reshape(N, -1))


class AcgEncoder(nn.Module):
    """2D-CNN encoder for 3D ACG.  Input (N, 10, 100) → (N, 32).
    Kernel sizes mirror the existing ConvolutionalEncoder in
    celltype_ibl/src/celltype_ibl/models/encoders.py."""
    def __init__(self, out_dim: int = 32, acg_FR: int = 10, acg_T: int = 100):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8,  kernel_size=(1, 10)),
            nn.AvgPool2d(2, 2),
            _gn(8),  nn.ReLU(inplace=True),
            nn.Conv2d(8, 16, kernel_size=(5, 1)),
            nn.AvgPool2d(1, 2),
            _gn(16), nn.ReLU(inplace=True),
        )
        # Compute flat dim from a dummy pass
        with torch.no_grad():
            dummy = torch.zeros(1, 1, acg_FR, acg_T)
            flat_dim = self.conv(dummy).flatten(1).shape[1]
        self.proj = nn.Sequential(nn.Linear(flat_dim, out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 10, 100)
        x = x.unsqueeze(1)              # (N, 1, 10, 100)
        x = self.conv(x).flatten(1)    # (N, flat_dim)
        return self.proj(x)            # (N, out_dim)


class Signal1DEncoder(nn.Module):
    """MLP encoder for 1D signal features (stlfp/stpc).
    Input (N, in_dim) → (N, out_dim)."""
    def __init__(self, in_dim: int, out_dim: int = 32, hidden: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden // 2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)   # (N, out_dim)


class LatentEncoder(nn.Module):
    """Small MLP projection for precomputed stage-1 latents (e.g. NEMO
    waveform/ACG latents loaded from disk).  Input (N, in_dim) → (N, out_dim)."""
    def __init__(self, in_dim: int, out_dim: int = 32, hidden: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChannelFeatureEncoder(nn.Module):
    """MLP encoder for per-channel voltage features (e.g. the rows of
    `raw_ephys_features_denoised.pqt` used by
    `spike_ephys.classifier.predictor.Predictor`), looked up at each
    neuron's peak channel.  Input (N, in_dim) → (N, out_dim)."""
    def __init__(self, in_dim: int, out_dim: int = 32, hidden: int = 128,
                 dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


STLFP_DIM = 250
STPC_DIM = 1000


class NemoWvfEncoder(nn.Module):
    """Wraps NEMO SingleWVFEncoder (128→300) with a learned projection to out_dim."""
    def __init__(self, out_dim: int = 32, freeze: bool = False):
        super().__init__()
        from nemo.models.encoders import SingleWVFEncoder
        self.encoder = SingleWVFEncoder(wvf_dim=128)   # 128→300
        self.proj = nn.Linear(self.encoder.dim_rep, out_dim)
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(x))              # (N, out_dim)


class NemoAcgEncoder(nn.Module):
    """Wraps NEMO ConvolutionalEncoder (10×100→200) with a learned projection to out_dim."""
    def __init__(self, out_dim: int = 32, freeze: bool = False):
        super().__init__()
        from nemo.models.encoders import ConvolutionalEncoder
        self.encoder = ConvolutionalEncoder(dim_rep=200, acg_shape=(10, 100), activation="gelu")
        self.proj = nn.Linear(self.encoder.dim_rep, out_dim)
        if freeze:
            for p in self.encoder.parameters():
                p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, 10, 100)
        return self.proj(self.encoder(x.unsqueeze(1)))  # (N, out_dim)


class ResNetWvfEncoder(nn.Module):
    """1D ResNet encoder for single-channel waveforms.
    Wraps nemo.models.encoders.ResNetWVFEncoder with a learned projection to out_dim.
    Input (N, T) → (N, out_dim)."""
    def __init__(self, out_dim: int = 32, wvf_T: int = 128,
                 base_channels: int = 32, dropout: float = 0.1, dim_rep: int = 256):
        super().__init__()
        from nemo.models.encoders import ResNetWVFEncoder
        self.encoder = ResNetWVFEncoder(
            wvf_dim=wvf_T, base_channels=base_channels,
            dropout=dropout, dim_rep=dim_rep,
        )
        self.proj = nn.Linear(self.encoder.dim_rep, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.encoder(x))   # (N, out_dim)


class ResNetAcgEncoder(nn.Module):
    """2D ResNet encoder for 3D ACG.
    Wraps nemo.models.encoders.ResNetACGEncoder with a learned projection to out_dim.
    Input (N, FR, T) → (N, out_dim)."""
    def __init__(self, out_dim: int = 32, acg_FR: int = 10, acg_T: int = 100,
                 base_channels: int = 16, dropout: float = 0.2, dim_rep: int = 200):
        super().__init__()
        from nemo.models.encoders import ResNetACGEncoder
        self.encoder = ResNetACGEncoder(
            acg_shape=(acg_FR, acg_T), base_channels=base_channels,
            dropout=dropout, dim_rep=dim_rep,
        )
        self.proj = nn.Linear(self.encoder.dim_rep, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, FR, T)
        return self.proj(self.encoder(x.unsqueeze(1)))   # (N, out_dim)


def _nemo_state_dicts(ckpt_path: str | Path):
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model_state_dict"]
    wvf_sd = {k[len("wvf_encoder."):]: v for k, v in sd.items() if k.startswith("wvf_encoder.")}
    acg_sd = {k[len("acg_encoder."):]: v for k, v in sd.items() if k.startswith("acg_encoder.")}
    return wvf_sd, acg_sd


def load_nemo_encoders(ckpt_path: str | Path, wvf_enc: NemoWvfEncoder,
                       acg_enc: NemoAcgEncoder) -> None:
    wvf_sd, acg_sd = _nemo_state_dicts(ckpt_path)
    wvf_enc.encoder.load_state_dict(wvf_sd, strict=True)
    acg_enc.encoder.load_state_dict(acg_sd, strict=True)


def _load_nemo_wvf_only(ckpt_path: str | Path, wvf_enc: NemoWvfEncoder) -> None:
    wvf_sd, _ = _nemo_state_dicts(ckpt_path)
    wvf_enc.encoder.load_state_dict(wvf_sd, strict=True)


# Target-location coordinate stats (mm) for fixed standardization.
# Computed from channels.pqt (2026_W09): per-channel x_target/y_target/z_target.
BREGMA_MEAN = torch.tensor([-1.1, -2.3, -5.1], dtype=torch.float32)
BREGMA_STD  = torch.tensor([ 1.6,  2.2,  1.3], dtype=torch.float32)


def _standardize_loc(loc: torch.Tensor) -> torch.Tensor:
    """Fixed z-score standardization of bregma XYZ (mm) → ~[-1, 1] range."""
    return (loc - BREGMA_MEAN.to(loc.device)) / BREGMA_STD.to(loc.device)


class FeatureFusion(nn.Module):
    """cat([wvf, acg, optional target_loc, optional channel_feat]) → (N, out_dim)"""
    def __init__(self, wvf_dim: int = 32, acg_dim: int = 32, out_dim: int = 32,
                 use_target_loc: bool = False, loc_dim: int = 3,
                 normalize_loc: bool = True, ch_feat_dim: int = 0):
        super().__init__()
        self.use_target_loc = use_target_loc
        self.normalize_loc = normalize_loc
        self.ch_feat_dim = ch_feat_dim
        in_dim = (wvf_dim + acg_dim
                  + (loc_dim if use_target_loc else 0)
                  + ch_feat_dim)
        self.net = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            _gn(out_dim),
            nn.ReLU(inplace=True),
        )

    def forward(self, wvf_feat: torch.Tensor, acg_feat: torch.Tensor,
                target_loc: torch.Tensor | None = None,
                ch_feat: torch.Tensor | None = None) -> torch.Tensor:
        parts = [wvf_feat, acg_feat]
        if self.use_target_loc:
            loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
            parts.append(loc)
        if self.ch_feat_dim > 0:
            parts.append(ch_feat)
        return self.net(torch.cat(parts, dim=-1))


# ─────────────────────────────────────────────────────────────────────────────
# Point Transformer blocks (faithfully from POSTECH repo)
# ─────────────────────────────────────────────────────────────────────────────

class PointTransformerLayer(nn.Module):
    """Vector self-attention with relative position encoding (Eq.1 of the paper).
    All pointops calls replaced with pure-PyTorch equivalents."""
    def __init__(self, in_planes: int, out_planes: int,
                 share_planes: int = 8, nsample: int = 16):
        super().__init__()
        self.out_planes = out_planes
        self.share_planes = share_planes
        self.nsample = nsample
        self.linear_q = nn.Linear(in_planes, out_planes)
        self.linear_k = nn.Linear(in_planes, out_planes)
        self.linear_v = nn.Linear(in_planes, out_planes)
        # Position encoding MLP:  R^3 → R^out_planes
        self.linear_p = nn.Sequential(
            nn.Linear(3, 3),
            _gn(3), nn.ReLU(inplace=True),
            nn.Linear(3, out_planes),
        )
        # Attention weight MLP
        self.linear_w = nn.Sequential(
            _gn(out_planes), nn.ReLU(inplace=True),
            nn.Linear(out_planes, out_planes // share_planes),
            _gn(out_planes // share_planes), nn.ReLU(inplace=True),
            nn.Linear(out_planes // share_planes, out_planes // share_planes),
        )
        self.softmax = nn.Softmax(dim=1)

    def forward(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """p: (N,3)  x: (N, in_planes)  →  (N, out_planes)"""
        N = p.shape[0]
        k = max(1, min(self.nsample, N - 1))

        x_q = self.linear_q(x)                                    # (N, D)
        x_k = query_and_group(k, p, p, self.linear_k(x),
                               use_xyz=True)                       # (N, k, 3+D)
        x_v = query_and_group(k, p, p, self.linear_v(x),
                               use_xyz=False)                      # (N, k, D)

        p_r_raw, x_k = x_k[:, :, :3], x_k[:, :, 3:]              # relative pos, key feat

        # Apply position encoding MLP
        # p_r_raw: (N, k, 3)  →  process through sequential layers
        p_r = p_r_raw
        for layer in self.linear_p:
            if isinstance(layer, nn.GroupNorm):
                # GN expects (batch, C, *); reshape (N, k, C) → (N*k, C) → add dummy → GN → remove
                p_r = layer(p_r.reshape(-1, p_r.shape[-1]).unsqueeze(-1)).squeeze(-1).reshape(N, k, -1)
            else:
                p_r = layer(p_r)
        # p_r: (N, k, out_planes)

        w = x_k - x_q.unsqueeze(1) + p_r                          # (N, k, D)
        for layer in self.linear_w:
            if isinstance(layer, nn.GroupNorm):
                w = layer(w.reshape(-1, w.shape[-1]).unsqueeze(-1)).squeeze(-1).reshape(N, k, -1)
            else:
                w = layer(w)
        w = self.softmax(w)                                        # (N, k, D//share)

        # Weighted aggregation
        n, nsamp, D = x_v.shape
        s = self.share_planes
        out = ((x_v + p_r).view(n, nsamp, s, D // s) *
               w.unsqueeze(2)).sum(1).view(n, D)                   # (N, D)
        return out


class PointTransformerBlock(nn.Module):
    """Bottleneck residual block: Linear→BN→ReLU→PTLayer→BN→Linear→BN + skip→ReLU."""
    expansion = 1

    def __init__(self, in_planes: int, planes: int,
                 share_planes: int = 8, nsample: int = 16):
        super().__init__()
        self.linear1 = nn.Linear(in_planes, planes, bias=False)
        self.gn1 = _gn(planes)
        self.transformer = PointTransformerLayer(planes, planes, share_planes, nsample)
        self.gn2 = _gn(planes)
        self.linear3 = nn.Linear(planes, planes * self.expansion, bias=False)
        self.gn3 = _gn(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = self.relu(self.gn1(self.linear1(x)))
        x = self.relu(self.gn2(self.transformer(p, x)))
        x = self.gn3(self.linear3(x))
        x += identity
        return self.relu(x)


# ─────────────────────────────────────────────────────────────────────────────
# Transition Down / Up
# ─────────────────────────────────────────────────────────────────────────────

class TransitionDown(nn.Module):
    """Downsampling via FPS + kNN aggregation (max-pool + MLP)."""
    def __init__(self, in_planes: int, out_planes: int,
                 stride: int = 1, nsample: int = 16):
        super().__init__()
        self.stride = stride
        self.nsample = nsample
        if stride != 1:
            self.linear = nn.Linear(3 + in_planes, out_planes, bias=False)
            self.pool = nn.AdaptiveMaxPool1d(1)   # handles variable k
        else:
            self.linear = nn.Linear(in_planes, out_planes, bias=False)
        self.gn = _gn(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, p: torch.Tensor,
                x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """p: (N,3)  x: (N, in_planes)  →  new_p: (M,3)  new_x: (M, out_planes)"""
        if self.stride != 1:
            M = max(4, p.shape[0] // self.stride)
            fps_idx = furthest_point_sample(p, M)      # (M,)
            new_p = p[fps_idx]                          # (M, 3)
            k = min(self.nsample, p.shape[0])
            # grouped: (M, k, 3+in_planes)
            grouped = query_and_group(k, p, new_p, x, use_xyz=True)
            # Linear + GN + ReLU: apply per (M*k) points then pool
            grouped = grouped.reshape(-1, grouped.shape[-1])  # (M*k, 3+in)
            grouped = self.relu(self.gn(self.linear(grouped))) # (M*k, out)
            grouped = grouped.reshape(M, k, -1).permute(0, 2, 1)  # (M, out, k)
            new_x = self.pool(grouped).squeeze(-1)             # (M, out)
            return new_p, new_x
        else:
            return p, self.relu(self.gn(self.linear(x)))


class TransitionUp(nn.Module):
    """Upsampling via IDW interpolation + skip-connection fusion."""
    def __init__(self, in_planes: int, out_planes: int | None = None):
        super().__init__()
        if out_planes is None:
            # head: self-fusion only (global mean + concat)
            self.linear1 = nn.Sequential(
                nn.Linear(2 * in_planes, in_planes),
                _gn(in_planes), nn.ReLU(inplace=True),
            )
            self.linear2 = nn.Sequential(
                nn.Linear(in_planes, in_planes), nn.ReLU(inplace=True),
            )
            self.out_planes = in_planes
        else:
            self.linear1 = nn.Sequential(
                nn.Linear(out_planes, out_planes),
                _gn(out_planes), nn.ReLU(inplace=True),
            )
            self.linear2 = nn.Sequential(
                nn.Linear(in_planes, out_planes),
                _gn(out_planes), nn.ReLU(inplace=True),
            )
            self.out_planes = out_planes

    def forward(self, p1: torch.Tensor, x1: torch.Tensor,
                p2: torch.Tensor | None = None,
                x2: torch.Tensor | None = None) -> torch.Tensor:
        """
        Head mode (p2 is None): global-mean self-fusion.
        Skip mode: interpolate x2 from p2→p1, add skip x1.
        p1, x1 = dense (decoder target)
        p2, x2 = sparse (encoder output)
        """
        if p2 is None:
            # head: concat each point with global mean
            global_mean = self.linear2(x1.mean(0, keepdim=True)).expand(x1.shape[0], -1)
            return self.linear1(torch.cat([x1, global_mean], dim=-1))
        else:
            x_interp = interpolation(p2, p1, self.linear2(x2))  # (N_dense, out)
            return self.linear1(x_interp) + self.linear1[0](self.linear1[0].weight.new_zeros(1)) * 0  # skip via linear1 on x1
            # Correct skip: linear1 is applied to x1 (skip), linear2 to x2 (sparse)


def _make_dec_skip(x1: torch.Tensor, p1: torch.Tensor,
                   x2: torch.Tensor, p2: torch.Tensor,
                   tu: TransitionUp) -> torch.Tensor:
    """Helper: interpolate x2→p1, add projected skip x1."""
    x_interp = interpolation(p2, p1, tu.linear2(x2))  # (N1, out)
    return tu.linear1(x_interp) + tu.linear1(tu.linear2(x1)
                                               if tu.linear1[0].in_features == tu.out_planes
                                               else x_interp)


# ─────────────────────────────────────────────────────────────────────────────
# Full segmentation model
# ─────────────────────────────────────────────────────────────────────────────

def _make_enc(in_planes_ref: list, block: type, planes: int, n_blocks: int,
              share_planes: int, stride: int, nsample: int) -> nn.ModuleList:
    layers = nn.ModuleList()
    layers.append(TransitionDown(in_planes_ref[0], planes, stride=stride, nsample=nsample))
    in_planes_ref[0] = planes
    for _ in range(n_blocks):
        layers.append(block(in_planes_ref[0], planes, share_planes, nsample))
    return layers


def _make_dec(in_planes_ref: list, block: type, planes: int, n_blocks: int,
              share_planes: int, nsample: int, is_head: bool) -> nn.ModuleList:
    layers = nn.ModuleList()
    layers.append(TransitionUp(in_planes_ref[0], None if is_head else planes))
    in_planes_ref[0] = planes
    for _ in range(n_blocks):
        layers.append(block(in_planes_ref[0], planes, share_planes, nsample))
    return layers


class NeuronSegmenter(nn.Module):
    """
    Point Transformer U-Net for per-neuron Cosmos-level brain region segmentation.

    3 encoder + 3 decoder stages (adapted from original 5+5 for small N).
    planes = [32, 64, 128],  strides = [1, 4, 4],  nsample = [8, 16, 16]
    """
    def __init__(self, n_classes: int,
                 wvf_T: int = 128,
                 acg_FR: int = 10, acg_T: int = 100,
                 feat_dim: int = 32,
                 planes: list | None = None,
                 strides: list | None = None,
                 nsamples: list | None = None,
                 share_planes: int = 8,
                 wvf_only: bool = False,
                 nemo_ckpt: str | None = None,
                 freeze_nemo: bool = False,
                 use_target_loc: bool = False,
                 normalize_loc: bool = False,
                 n_merfish: int = 0,
                 merfish_only: bool = False,
                 feature_type: str = "wvf_acg",
                 multichan_wvf: bool = False,
                 wvf_n_channels: int = 40,
                 multichan_hidden: tuple[int, ...] = (1024, 512),
                 multichan_initial_conv: bool = False,
                 exclude_stlfp: bool = False,
                 use_channel_features: bool = False,
                 n_channel_features: int = 0,
                 ch_feat_hidden: int = 128,
                 wvf_encoder: str = "mlp",
                 acg_encoder: str = "cnn",
                 wvf_latent_dim: int = 64,
                 acg_latent_dim: int = 64,
                 latent_hidden: int = 128,
                 latent_dropout: float = 0.1,
                 mlp_classifier: bool = False):
        """
        wvf_encoder : "mlp" (default), "multichan", "resnet", or "latent".
                      "latent" expects precomputed (N, wvf_latent_dim) inputs
                      (e.g. stage-1 NEMO latents loaded from disk) and applies
                      only a small projection MLP — no raw-waveform encoding.
                      Legacy ``multichan_wvf=True`` maps to "multichan".
                      Ignored when ``nemo_ckpt`` is set (NEMO ckpts use the
                      MLP/CNN architecture).
        acg_encoder : "cnn" (default), "resnet", or "latent". "latent" expects
                      precomputed (N, acg_latent_dim) inputs. Same NEMO caveat.
        wvf_latent_dim / acg_latent_dim : input dim when the corresponding
                      encoder is "latent" (default 64 — matches stage-1 NEMO).
        """
        super().__init__()
        self.merfish_only = merfish_only
        self.mlp_classifier = mlp_classifier
        self.feature_type = feature_type
        # Legacy: multichan_wvf=True ⇒ wvf_encoder="multichan" (unless caller
        # explicitly set wvf_encoder).
        if multichan_wvf and wvf_encoder == "mlp":
            wvf_encoder = "multichan"
        if wvf_encoder not in ("mlp", "multichan", "resnet", "latent"):
            raise ValueError(f"wvf_encoder must be 'mlp', 'multichan', 'resnet', or 'latent'; got {wvf_encoder!r}")
        if acg_encoder not in ("cnn", "resnet", "latent"):
            raise ValueError(f"acg_encoder must be 'cnn', 'resnet', or 'latent'; got {acg_encoder!r}")
        if multichan_wvf and wvf_encoder == "latent":
            raise ValueError("wvf_encoder='latent' is incompatible with multichan_wvf=True "
                             "(precomputed latents already collapse the channel axis).")
        self.wvf_encoder_type = wvf_encoder
        self.acg_encoder_type = acg_encoder
        self.wvf_latent_dim = wvf_latent_dim
        self.acg_latent_dim = acg_latent_dim
        self.multichan_wvf = (wvf_encoder == "multichan")
        self.wvf_n_channels = wvf_n_channels
        self.use_channel_features = use_channel_features
        self.n_channel_features = n_channel_features
        if use_channel_features and n_channel_features <= 0:
            raise ValueError("use_channel_features=True requires n_channel_features > 0")
        # When feature_type="all" and exclude_stlfp=True, the stLFP branch is
        # dropped (no encoder, not concatenated into fusion).
        self.exclude_stlfp = exclude_stlfp and feature_type == "all"
        planes   = planes   or [32, 64, 128]
        strides  = strides  or [1,  4,  4  ]
        nsamples = nsamples or [8,  16, 16  ]
        block = PointTransformerBlock
        self.wvf_only = wvf_only

        def _mk_wvf_enc() -> nn.Module:
            if wvf_encoder == "latent":
                return LatentEncoder(in_dim=wvf_latent_dim, out_dim=feat_dim,
                                     hidden=latent_hidden, dropout=latent_dropout)
            if wvf_encoder == "resnet":
                return ResNetWvfEncoder(out_dim=feat_dim, wvf_T=wvf_T)
            if wvf_encoder == "multichan":
                return MultichannelWvfEncoder(
                    out_dim=feat_dim, wvf_T=wvf_T, n_channels=wvf_n_channels,
                    hidden_dims=multichan_hidden,
                    initial_conv=multichan_initial_conv,
                )
            return WvfEncoder(out_dim=feat_dim)

        def _mk_acg_enc() -> nn.Module:
            if acg_encoder == "latent":
                return LatentEncoder(in_dim=acg_latent_dim, out_dim=feat_dim,
                                     hidden=latent_hidden, dropout=latent_dropout)
            if acg_encoder == "resnet":
                return ResNetAcgEncoder(out_dim=feat_dim, acg_FR=acg_FR, acg_T=acg_T)
            return AcgEncoder(out_dim=feat_dim, acg_FR=acg_FR, acg_T=acg_T)

        # Feature encoders
        self.signal_enc = None
        self.stlfp_enc = None
        self.stpc_enc = None
        if feature_type == "target_only":
            # No physiology; only target_loc is used as feature
            self.wvf_enc = None
            self.acg_enc = None
        elif feature_type == "all":
            # Combined: wvf + acg + (stlfp) + stpc
            self.wvf_enc = _mk_wvf_enc()
            self.acg_enc = _mk_acg_enc()
            if not self.exclude_stlfp:
                self.stlfp_enc = Signal1DEncoder(STLFP_DIM, feat_dim)
            self.stpc_enc = Signal1DEncoder(STPC_DIM, feat_dim)
        elif feature_type in ("stlfp", "stpc"):
            signal_dim = STLFP_DIM if feature_type == "stlfp" else STPC_DIM
            self.signal_enc = Signal1DEncoder(signal_dim, feat_dim)
            self.wvf_enc = None
            self.acg_enc = None
        elif nemo_ckpt is not None:
            if wvf_encoder == "multichan":
                raise ValueError("nemo_ckpt is incompatible with wvf_encoder='multichan' "
                                 "(NEMO SingleWVFEncoder is single-channel only).")
            if wvf_encoder == "resnet" or acg_encoder == "resnet":
                raise ValueError("nemo_ckpt is incompatible with the 'resnet' encoder "
                                 "(NEMO checkpoints use the MLP/CNN architecture).")
            if wvf_encoder == "latent" or acg_encoder == "latent":
                raise ValueError("nemo_ckpt is incompatible with the 'latent' encoder "
                                 "(latent inputs are already encoded; nothing to load into).")
            self.wvf_enc = NemoWvfEncoder(out_dim=feat_dim, freeze=freeze_nemo)
            if wvf_only:
                self.acg_enc = None
                _load_nemo_wvf_only(nemo_ckpt, self.wvf_enc)
            else:
                self.acg_enc = NemoAcgEncoder(out_dim=feat_dim, freeze=freeze_nemo)
                load_nemo_encoders(nemo_ckpt, self.wvf_enc, self.acg_enc)
        else:
            self.wvf_enc = _mk_wvf_enc()
            if not wvf_only:
                self.acg_enc = _mk_acg_enc()
            else:
                self.acg_enc = None

        self.use_target_loc = use_target_loc
        self.normalize_loc = normalize_loc
        loc_dim = 3

        # Per-channel voltage-feature encoder (peak-channel lookup of
        # raw_ephys_features_denoised.pqt; see predictor.py).
        if use_channel_features:
            self.ch_feat_enc = ChannelFeatureEncoder(
                in_dim=n_channel_features, out_dim=feat_dim,
                hidden=ch_feat_hidden,
            )
            ch_extra_dim = feat_dim
        else:
            self.ch_feat_enc = None
            ch_extra_dim = 0

        if feature_type == "target_only":
            # Only target_loc (+ optional channel features) as input.
            assert use_target_loc, "feature_type='target_only' requires use_target_loc=True"
            in_dim = loc_dim + ch_extra_dim
            self.fusion = nn.Sequential(
                nn.Linear(in_dim, planes[0]),
                _gn(planes[0]),
                nn.ReLU(inplace=True),
            )
        elif feature_type == "all":
            n_enc = 3 if self.exclude_stlfp else 4
            in_dim = (feat_dim * n_enc
                      + (loc_dim if use_target_loc else 0)
                      + ch_extra_dim)
            self.fusion = nn.Sequential(
                nn.Linear(in_dim, planes[0]),
                _gn(planes[0]),
                nn.ReLU(inplace=True),
            )
        elif feature_type in ("stlfp", "stpc") or wvf_only:
            in_dim = (feat_dim
                      + (loc_dim if use_target_loc else 0)
                      + ch_extra_dim)
            self.fusion = nn.Sequential(
                nn.Linear(in_dim, planes[0]),
                _gn(planes[0]),
                nn.ReLU(inplace=True),
            )
        else:
            self.fusion = FeatureFusion(feat_dim, feat_dim, out_dim=planes[0],
                                        use_target_loc=use_target_loc,
                                        loc_dim=loc_dim,
                                        normalize_loc=normalize_loc,
                                        ch_feat_dim=ch_extra_dim)

        # Encoder + Decoder (skipped in mlp_classifier mode — fuse → cls directly)
        if not self.mlp_classifier:
            cur = [planes[0]]
            self.enc1 = _make_enc(cur, block, planes[0], 2, share_planes, strides[0], nsamples[0])
            self.enc2 = _make_enc(cur, block, planes[1], 3, share_planes, strides[1], nsamples[1])
            self.enc3 = _make_enc(cur, block, planes[2], 2, share_planes, strides[2], nsamples[2])

            self.dec3 = _make_dec(cur, block, planes[2], 2, share_planes, nsamples[2], is_head=True)
            cur[0] = planes[2]
            self.dec2 = _make_dec(cur, block, planes[1], 2, share_planes, nsamples[1], is_head=False)
            cur[0] = planes[1]
            self.dec1 = _make_dec(cur, block, planes[0], 2, share_planes, nsamples[0], is_head=False)

        # Classification head (skip if merfish_only)
        self.cls = nn.Sequential(
            nn.Linear(planes[0], planes[0]),
            _gn(planes[0]), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(planes[0], n_classes),
        ) if not merfish_only else None

        # MERFISH cell-type prediction head
        self.merfish_head = nn.Sequential(
            nn.Linear(planes[0], planes[0]),
            _gn(planes[0]), nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(planes[0], n_merfish),
        ) if n_merfish > 0 else None

    def _run_enc_stage(self, stage: nn.ModuleList,
                       p: torch.Tensor,
                       x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        td = stage[0]
        p, x = td(p, x)
        for blk in stage[1:]:
            x = blk(p, x)
        return p, x

    def _encode_wvf(self, wvf: torch.Tensor,
                    wvf_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Dispatch to the configured waveform encoder (single-channel, multi-channel,
        or precomputed latent)."""
        wvf = wvf.float()
        if self.wvf_encoder_type == "latent":
            return self.wvf_enc(wvf)
        if self.multichan_wvf:
            return self.wvf_enc(wvf, wvf_mask.float() if wvf_mask is not None else None)
        return self.wvf_enc(wvf)

    def forward(self, p0: torch.Tensor,
                wvf: torch.Tensor | None = None,
                acg: torch.Tensor | None = None,
                target_loc: torch.Tensor | None = None,
                signal_1d: torch.Tensor | None = None,
                stlfp: torch.Tensor | None = None,
                stpc: torch.Tensor | None = None,
                wvf_mask: torch.Tensor | None = None,
                channel_features: torch.Tensor | None = None,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        p0         : (N, 3)              probe-relative XYZ in mm (for PT geometry)
        wvf        : (N, 128)            single-channel waveform, OR
                     (N, 128, C)         multichannel waveform if multichan_wvf=True, OR
                     (N, wvf_latent_dim) precomputed latent if wvf_encoder="latent"
        wvf_mask   : (N, C)              valid-channel mask for multichan (optional)
        acg        : (N, 10, 100)        3D ACG (second half), OR
                     (N, acg_latent_dim) precomputed latent if acg_encoder="latent"
        target_loc : (N, 3)              bregma XYZ in mm (optional, for feature fusion)
        signal_1d  : (N, D)              stlfp (D=250) or stpc (D=1000) features
        stlfp      : (N, 250)            spike-triggered LFP (for feature_type="all")
        stpc       : (N, 1000)           spike-triggered pop coupling (for feature_type="all")
        channel_features : (N, n_channel_features)
                     per-channel voltage features looked up at each neuron's
                     peak channel (same columns as
                     ephys_atlas.features.voltage_features_set; see
                     predictor.py). Required when use_channel_features=True.
        returns (logits (N, n_classes), merfish_logits (N, n_merfish) or None)
        """
        # Ensure float32 (guard against float64 from numpy)
        p0 = p0.float()
        if target_loc is not None:
            target_loc = target_loc.float()

        # Encode per-channel voltage features once; concat into each branch.
        if self.use_channel_features:
            if channel_features is None:
                raise ValueError("channel_features is required when use_channel_features=True")
            ch_feat = self.ch_feat_enc(channel_features.float())   # (N, feat_dim)
        else:
            ch_feat = None

        # Encode physiology features
        if self.feature_type == "target_only":
            loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
            parts = [loc]
            if ch_feat is not None:
                parts.append(ch_feat)
            x0 = self.fusion(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
        elif self.feature_type == "all":
            wvf_f = self._encode_wvf(wvf, wvf_mask)
            acg_f = self.acg_enc(acg.float())
            stpc_f = self.stpc_enc(stpc.float())
            if self.exclude_stlfp:
                parts = [wvf_f, acg_f, stpc_f]
            else:
                stlfp_f = self.stlfp_enc(stlfp.float())
                parts = [wvf_f, acg_f, stlfp_f, stpc_f]
            if self.use_target_loc:
                loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
                parts.append(loc)
            if ch_feat is not None:
                parts.append(ch_feat)
            x0 = self.fusion(torch.cat(parts, dim=-1))
        elif self.feature_type in ("stlfp", "stpc"):
            signal_1d = signal_1d.float()
            feat = self.signal_enc(signal_1d)  # (N, feat_dim)
            parts = [feat]
            if self.use_target_loc:
                loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
                parts.append(loc)
            if ch_feat is not None:
                parts.append(ch_feat)
            x0 = self.fusion(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
        else:
            acg = acg.float() if acg is not None else None
            wvf_f = self._encode_wvf(wvf, wvf_mask)   # (N, feat_dim)
            if self.wvf_only:
                parts = [wvf_f]
                if self.use_target_loc:
                    loc = _standardize_loc(target_loc) if self.normalize_loc else target_loc
                    parts.append(loc)
                if ch_feat is not None:
                    parts.append(ch_feat)
                x0 = self.fusion(torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0])
            else:
                acg_f = self.acg_enc(acg)      # (N, feat_dim)
                x0 = self.fusion(wvf_f, acg_f, target_loc=target_loc,
                                  ch_feat=ch_feat)  # (N, planes[0])

        # MLP-classifier baseline: skip the entire PT encoder/decoder and
        # classify each neuron from its fused encoder features.
        if self.mlp_classifier:
            merfish_logits = self.merfish_head(x0) if self.merfish_head is not None else None
            region_logits = self.cls(x0) if self.cls is not None else None
            return region_logits, merfish_logits

        # Encoder
        p1, x1 = self._run_enc_stage(self.enc1, p0, x0)
        p2, x2 = self._run_enc_stage(self.enc2, p1, x1)
        p3, x3 = self._run_enc_stage(self.enc3, p2, x2)

        # Decoder – head at bottleneck
        tu3 = self.dec3[0]
        x3d = tu3(p3, x3)                  # head: global-mean self-fusion
        for blk in self.dec3[1:]:
            x3d = blk(p3, x3d)

        # Upsample p3→p2 with skip x2
        tu2 = self.dec2[0]
        x2_proj = tu2.linear2(x3d)
        x2d = interpolation(p3, p2, x2_proj) + tu2.linear1(x2)
        for blk in self.dec2[1:]:
            x2d = blk(p2, x2d)

        # Upsample p2→p1 with skip x1
        tu1 = self.dec1[0]
        x1_proj = tu1.linear2(x2d)
        x1d = interpolation(p2, p1, x1_proj) + tu1.linear1(x1)
        for blk in self.dec1[1:]:
            x1d = blk(p1, x1d)

        merfish_logits = self.merfish_head(x1d) if self.merfish_head is not None else None
        region_logits = self.cls(x1d) if self.cls is not None else None
        return region_logits, merfish_logits


# ─────────────────────────────────────────────────────────────────────────────
# Quick smoke test
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    torch.manual_seed(0)
    N, n_classes = 87, 11

    p   = torch.randn(N, 3)
    wvf = torch.randn(N, 128)
    acg = torch.rand(N, 10, 100)

    n_merfish = 5
    model = NeuronSegmenter(n_classes=n_classes, n_merfish=n_merfish)
    print(model)
    total = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {total:,}")

    logits, merfish_logits = model(p, wvf, acg)
    print(f"Output shape: {logits.shape}  (expected {N} x {n_classes})")
    assert logits.shape == (N, n_classes), "Shape mismatch!"
    assert merfish_logits is not None and merfish_logits.shape == (N, n_merfish), "MERFISH shape mismatch!"
    print(f"MERFISH shape: {merfish_logits.shape}  (expected {N} x {n_merfish})")

    # Test without MERFISH head
    model2 = NeuronSegmenter(n_classes=n_classes, n_merfish=0)
    logits2, mf2 = model2(p, wvf, acg)
    assert mf2 is None, "Expected None MERFISH output when n_merfish=0"

    # Test with target_loc (bregma coords)
    bregma = torch.randn(N, 3) * 3 - torch.tensor([0.5, 3.5, 4.0])
    m3 = NeuronSegmenter(n_classes=n_classes, use_target_loc=True, normalize_loc=True)
    l3, _ = m3(p, wvf, acg, target_loc=bregma)
    assert l3.shape == (N, n_classes)

    m4 = NeuronSegmenter(n_classes=n_classes, use_target_loc=True, normalize_loc=False)
    l4, _ = m4(p, wvf, acg, target_loc=bregma)
    assert l4.shape == (N, n_classes)

    # Test stlfp feature type
    stlfp_in = torch.randn(N, STLFP_DIM)
    m5 = NeuronSegmenter(n_classes=n_classes, feature_type="stlfp")
    l5, _ = m5(p, signal_1d=stlfp_in)
    assert l5.shape == (N, n_classes)
    print(f"stlfp model params: {sum(pp.numel() for pp in m5.parameters()):,}")

    # Test stpc feature type
    stpc_in = torch.randn(N, STPC_DIM)
    m6 = NeuronSegmenter(n_classes=n_classes, feature_type="stpc")
    l6, _ = m6(p, signal_1d=stpc_in)
    assert l6.shape == (N, n_classes)
    print(f"stpc model params: {sum(pp.numel() for pp in m6.parameters()):,}")

    # Test stlfp + target_loc
    m7 = NeuronSegmenter(n_classes=n_classes, feature_type="stlfp",
                          use_target_loc=True, normalize_loc=True)
    l7, _ = m7(p, signal_1d=stlfp_in, target_loc=bregma)
    assert l7.shape == (N, n_classes)

    # Test combined "all" feature type
    m8 = NeuronSegmenter(n_classes=n_classes, feature_type="all",
                          use_target_loc=True, normalize_loc=True)
    l8, _ = m8(p, wvf=wvf, acg=acg, stlfp=stlfp_in, stpc=stpc_in, target_loc=bregma)
    assert l8.shape == (N, n_classes)
    print(f"all model params: {sum(pp.numel() for pp in m8.parameters()):,}")

    # Test multichannel waveform encoder (dartsort-style)
    C = 40
    wvf_mc = torch.randn(N, 128, C)
    wvf_mask = torch.ones(N, C)
    wvf_mask[:, -5:] = 0   # simulate padded channels

    m9 = NeuronSegmenter(n_classes=n_classes, multichan_wvf=True,
                         wvf_n_channels=C)
    l9, _ = m9(p, wvf=wvf_mc, acg=acg, wvf_mask=wvf_mask)
    assert l9.shape == (N, n_classes), "multichan wvf shape mismatch"
    print(f"multichan model params: {sum(pp.numel() for pp in m9.parameters()):,}")

    # Multichan + wvf_only + initial conv + target_loc
    m10 = NeuronSegmenter(n_classes=n_classes, multichan_wvf=True,
                          wvf_n_channels=C, wvf_only=True,
                          multichan_initial_conv=True,
                          use_target_loc=True, normalize_loc=True)
    l10, _ = m10(p, wvf=wvf_mc, wvf_mask=wvf_mask, target_loc=bregma)
    assert l10.shape == (N, n_classes)

    # Multichan inside feature_type="all"
    m11 = NeuronSegmenter(n_classes=n_classes, feature_type="all",
                          multichan_wvf=True, wvf_n_channels=C,
                          use_target_loc=True, normalize_loc=True)
    l11, _ = m11(p, wvf=wvf_mc, acg=acg, stlfp=stlfp_in, stpc=stpc_in,
                 target_loc=bregma, wvf_mask=wvf_mask)
    assert l11.shape == (N, n_classes)
    print(f"all+multichan params: {sum(pp.numel() for pp in m11.parameters()):,}")

    # Test per-channel voltage features (like the predictor.py feature set)
    F_ch = 50
    ch_feats = torch.randn(N, F_ch)
    m12 = NeuronSegmenter(n_classes=n_classes,
                          use_channel_features=True,
                          n_channel_features=F_ch)
    l12, _ = m12(p, wvf, acg, channel_features=ch_feats)
    assert l12.shape == (N, n_classes)
    print(f"wvf+acg+ch_feat params: {sum(pp.numel() for pp in m12.parameters()):,}")

    # Channel features combined with target_loc and feature_type="all"
    m13 = NeuronSegmenter(n_classes=n_classes, feature_type="all",
                          use_target_loc=True, normalize_loc=True,
                          use_channel_features=True, n_channel_features=F_ch)
    l13, _ = m13(p, wvf=wvf, acg=acg, stlfp=stlfp_in, stpc=stpc_in,
                 target_loc=bregma, channel_features=ch_feats)
    assert l13.shape == (N, n_classes)

    # target_only + channel features
    m14 = NeuronSegmenter(n_classes=n_classes, feature_type="target_only",
                          use_target_loc=True, normalize_loc=True,
                          use_channel_features=True, n_channel_features=F_ch)
    l14, _ = m14(p, target_loc=bregma, channel_features=ch_feats)
    assert l14.shape == (N, n_classes)

    # wvf_only + channel features
    m15 = NeuronSegmenter(n_classes=n_classes, wvf_only=True,
                          use_channel_features=True, n_channel_features=F_ch)
    l15, _ = m15(p, wvf=wvf, channel_features=ch_feats)
    assert l15.shape == (N, n_classes)

    # stlfp + channel features
    m16 = NeuronSegmenter(n_classes=n_classes, feature_type="stlfp",
                          use_channel_features=True, n_channel_features=F_ch)
    l16, _ = m16(p, signal_1d=stlfp_in, channel_features=ch_feats)
    assert l16.shape == (N, n_classes)

    # ResNet encoder option (default branch)
    m17 = NeuronSegmenter(n_classes=n_classes, wvf_encoder="resnet", acg_encoder="resnet")
    l17, _ = m17(p, wvf, acg)
    assert l17.shape == (N, n_classes), "resnet wvf+acg shape mismatch"
    print(f"resnet wvf+acg params: {sum(pp.numel() for pp in m17.parameters()):,}")

    # ResNet inside feature_type="all"
    m18 = NeuronSegmenter(n_classes=n_classes, feature_type="all",
                          wvf_encoder="resnet", acg_encoder="resnet",
                          use_target_loc=True, normalize_loc=True)
    l18, _ = m18(p, wvf=wvf, acg=acg, stlfp=stlfp_in, stpc=stpc_in, target_loc=bregma)
    assert l18.shape == (N, n_classes)

    # ResNet wvf only (acg dropped)
    m19 = NeuronSegmenter(n_classes=n_classes, wvf_encoder="resnet", wvf_only=True)
    l19, _ = m19(p, wvf=wvf)
    assert l19.shape == (N, n_classes)

    # Precomputed-latent encoder (e.g. stage-1 NEMO 64-d latents)
    D_w, D_a = 64, 64
    wvf_lat = torch.randn(N, D_w)
    acg_lat = torch.randn(N, D_a)

    # Both wvf+acg latents
    m20 = NeuronSegmenter(n_classes=n_classes,
                          wvf_encoder="latent", acg_encoder="latent",
                          wvf_latent_dim=D_w, acg_latent_dim=D_a)
    l20, _ = m20(p, wvf=wvf_lat, acg=acg_lat)
    assert l20.shape == (N, n_classes), "latent wvf+acg shape mismatch"
    print(f"latent wvf+acg params: {sum(pp.numel() for pp in m20.parameters()):,}")

    # Mixed: latent wvf + raw cnn acg
    m21 = NeuronSegmenter(n_classes=n_classes,
                          wvf_encoder="latent", wvf_latent_dim=D_w)
    l21, _ = m21(p, wvf=wvf_lat, acg=acg)
    assert l21.shape == (N, n_classes)

    # Latent wvf only (acg dropped)
    m22 = NeuronSegmenter(n_classes=n_classes,
                          wvf_encoder="latent", wvf_latent_dim=D_w,
                          wvf_only=True)
    l22, _ = m22(p, wvf=wvf_lat)
    assert l22.shape == (N, n_classes)

    # feature_type="all" with both latent encoders + raw stlfp/stpc
    m23 = NeuronSegmenter(n_classes=n_classes, feature_type="all",
                          wvf_encoder="latent", acg_encoder="latent",
                          wvf_latent_dim=D_w, acg_latent_dim=D_a,
                          use_target_loc=True, normalize_loc=True)
    l23, _ = m23(p, wvf=wvf_lat, acg=acg_lat,
                 stlfp=stlfp_in, stpc=stpc_in, target_loc=bregma)
    assert l23.shape == (N, n_classes)

    print("Smoke test passed.")
