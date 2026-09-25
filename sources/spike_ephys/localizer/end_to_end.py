"""
End-to-end differentiable classifier + localizer.

Trains a per-channel region classifier jointly with probe localization
via unrolled gradient descent through the differentiable atlas lookup.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from spike_ephys.localizer.model import (
    _sph2cart_torch,
    _trilinear_interpolate,
    _xyz_to_continuous_dims,
)

# ProbeTransformer, and the RoPE stack it is built from, now live in ibleatools: one definition
# shared by training here and public inference there, so the two can never drift apart.
# Re-exported so existing `from spike_ephys.localizer.end_to_end import ProbeTransformer`
# imports (predictor.py, the training scripts) keep working unchanged.
from ephysatlas.models.probe_transformer import ProbeTransformer  # noqa: F401


class ChannelClassifier(nn.Module):
    """Per-channel MLP: voltage features -> region logits."""

    def __init__(self, n_features, n_classes, hidden_dims=(256, 128), dropout=0.3):
        super().__init__()
        layers = []
        in_dim = n_features
        for h in hidden_dims:
            layers.extend([
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            in_dim = h
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        """x: (N, F) -> (N, C) raw logits."""
        return self.net(x)


class UnrolledLocalizer(nn.Module):
    """Differentiable probe localization via unrolled gradient descent.

    Given predicted region probabilities, runs K projected gradient descent
    steps on the localization loss (CE between atlas soft boundaries and
    predictions). The full computation graph is maintained so gradients
    flow back through the classifier.
    """

    def __init__(
        self,
        soft_boundaries,
        atlas_info,
        depths,
        n_steps=20,
        step_sizes=None,
    ):
        """
        Args:
            soft_boundaries: numpy array (total_voxels, C), can be memmap
            atlas_info: dict with keys 'xyz0', 'dxyz', 'xyz2dims', 'dims_shape'
            depths: numpy array of channel depths (meters)
            n_steps: number of unrolled gradient descent steps
            step_sizes: (6,) per-parameter step sizes, or None for defaults
        """
        super().__init__()
        self.soft_boundaries = soft_boundaries
        self.xyz0 = atlas_info["xyz0"]
        self.dxyz = atlas_info["dxyz"]
        self.xyz2dims = atlas_info["xyz2dims"]
        self.dims_shape = atlas_info["dims_shape"]
        self.depths = depths
        self.n_steps = n_steps

        if step_sizes is None:
            # Default step sizes tuned for the parameter scales:
            # xyz ~1e-3m range, angles ~30deg range, scale ~0.4 range
            step_sizes = [1e-5, 1e-5, 1e-5, 0.3, 0.3, 0.004]
        self.register_buffer(
            "step_sizes", torch.tensor(step_sizes, dtype=torch.float32)
        )

    def forward(self, probs, channels, init_params, bounds_lo, bounds_hi):
        """
        Args:
            probs: (N, C) softmax probabilities from classifier (requires grad)
            channels: channel indices (list or array)
            init_params: numpy (6,) initial [x, y, z, theta, phi, scaling]
            bounds_lo: numpy (6,) lower bounds
            bounds_hi: numpy (6,) upper bounds

        Returns:
            xyz: (N, 3) channel positions at optimized probe params
            params: (6,) optimized probe parameters
            atlas_probs: (N, C) atlas soft boundary probs at final position
        """
        dtype = probs.dtype
        device = probs.device

        # Run inner loop on CPU (trilinear interpolation indexes numpy arrays).
        # .cpu() is differentiable so gradients flow back to GPU classifier.
        # torch.enable_grad() ensures autograd works even under @torch.no_grad().
        with torch.enable_grad():
            probs_cpu = probs.cpu()

            params = torch.tensor(init_params, dtype=dtype, requires_grad=True)
            lo = torch.tensor(bounds_lo, dtype=dtype)
            hi = torch.tensor(bounds_hi, dtype=dtype)
            step = self.step_sizes.cpu().to(dtype=dtype)
            channel_depths = torch.tensor(
                self.depths[channels], dtype=dtype
            )

            log2_probs = torch.log2(probs_cpu + 1e-7)
            N = probs_cpu.shape[0]

            for _ in range(self.n_steps):
                # params -> channel xyz -> atlas soft boundaries
                x, y, z, theta, phi, scaling = (
                    params[0], params[1], params[2],
                    params[3], params[4], params[5],
                )
                dx, dy, dz = _sph2cart_torch(
                    channel_depths * scaling, theta, phi
                )
                xyz_t = torch.stack([dx + x, dy + y, dz + z], dim=-1)

                i_dims = _xyz_to_continuous_dims(
                    xyz_t, self.xyz0, self.dxyz, self.xyz2dims
                )
                atlas_probs = _trilinear_interpolate(
                    self.soft_boundaries, i_dims, self.dims_shape
                ).to(dtype=dtype)

                # Inner loss: cross-entropy between atlas and predicted probs
                inner_loss = -torch.sum(atlas_probs * log2_probs) / N

                # Gradient w.r.t. params only (not probs — that's for outer loss)
                grad = torch.autograd.grad(
                    inner_loss, params, create_graph=self.training,
                )[0]

                # Projected gradient step
                params = params - step * grad
                params = torch.max(torch.min(params, hi), lo)

            # Final channel positions and atlas probs from optimized params
            x, y, z, theta, phi, scaling = (
                params[0], params[1], params[2],
                params[3], params[4], params[5],
            )
            dx, dy, dz = _sph2cart_torch(
                channel_depths * scaling, theta, phi
            )
            xyz = torch.stack([dx + x, dy + y, dz + z], dim=-1)

            # Atlas probs at final optimized position
            i_dims_final = _xyz_to_continuous_dims(
                xyz, self.xyz0, self.dxyz, self.xyz2dims
            )
            final_atlas_probs = _trilinear_interpolate(
                self.soft_boundaries, i_dims_final, self.dims_shape
            ).to(dtype=dtype)

        # Move results back to the classifier's device
        return xyz.to(device), params.to(device), final_atlas_probs.to(device)


class EndToEndModel(nn.Module):
    """Combined per-channel classifier + unrolled differentiable localizer.

    Training loss:
        L = L_classify + lambda_loc * L_position

    where:
        L_classify = CE(predicted_probs, true_labels)  (per-channel accuracy)
        L_position = MSE(optimized_xyz, true_xyz)      (localization quality)

    The localization loss provides a spatial coherence signal that encourages
    the classifier to produce predictions consistent along the probe trajectory.
    """

    def __init__(
        self,
        n_features,
        n_classes,
        soft_boundaries,
        atlas_info,
        depths,
        hidden_dims=(256, 128),
        n_steps=20,
        step_sizes=None,
        skip_localizer=False,
        dropout=0.3,
    ):
        super().__init__()
        self.skip_localizer = skip_localizer
        self.classifier = ChannelClassifier(
            n_features, n_classes, hidden_dims, dropout=dropout,
        )
        self.localizer = UnrolledLocalizer(
            soft_boundaries, atlas_info, depths, n_steps, step_sizes,
        )
        self.n_classes = n_classes

    def forward(self, features, channels, init_params, bounds_lo, bounds_hi):
        """
        Args:
            features: (N, F) per-channel voltage features
            channels: channel indices
            init_params: (6,) planned insertion parameters
            bounds_lo, bounds_hi: (6,) parameter bounds

        Returns:
            logits: (N, C) raw class logits
            xyz: (N, 3) localized channel positions
            loc_params: (6,) optimized probe parameters
            atlas_probs: (N, C) atlas probs at localized position (or None)
        """
        logits = self.classifier(features)
        if self.skip_localizer:
            xyz = torch.zeros(features.shape[0], 3, device=features.device)
            loc_params = torch.zeros(6, device=features.device)
            atlas_probs = None
        else:
            probs = F.softmax(logits, dim=-1)
            xyz, loc_params, atlas_probs = self.localizer(
                probs, channels, init_params, bounds_lo, bounds_hi,
            )
        return logits, xyz, loc_params, atlas_probs

    def compute_loss(
        self,
        logits,
        labels,
        atlas_probs=None,
        lambda_loc=1.0,
        class_weights=None,
    ):
        """Combined classification + spatial coherence loss.

        Args:
            logits: (N, C) raw class logits
            labels: (N,) true region class indices (0..C-1)
            atlas_probs: (N, C) atlas soft boundary probs at localized position
            lambda_loc: weight for matching CE loss
            class_weights: (C,) optional per-class weights for CE loss

        Returns:
            total_loss, dict of individual losses
        """
        ce_loss = F.cross_entropy(logits, labels, weight=class_weights)

        if atlas_probs is not None and lambda_loc > 0:
            # Matching CE: atlas probs (detached) as soft labels for classifier
            # Detach atlas_probs so gradients only flow through log_softmax,
            # not back through the unrolled localizer optimization.
            log_probs = F.log_softmax(logits, dim=-1)
            match_ce = -torch.sum(atlas_probs.detach() * log_probs) / logits.shape[0]
            total = ce_loss + lambda_loc * match_ce
        else:
            match_ce = torch.tensor(0.0)
            total = ce_loss

        return total, {
            "ce": ce_loss.item(),
            "match_ce": match_ce.item(),
            "total": total.item(),
        }
