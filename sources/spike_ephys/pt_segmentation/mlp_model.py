"""
MLP baseline for per-neuron brain region classification.

Each neuron is classified independently using only its waveform and ACG —
no spatial context from neighbouring neurons. Reuses WvfEncoder, AcgEncoder,
and FeatureFusion from the Point Transformer model.

Input per probe:
    p  : (N, 3)        – ignored (accepted for interface compatibility)
    wvf: (N, 128)      – single-channel waveform (peak-aligned, normalised)
    acg: (N, 10, 100)  – 3D ACG second half (log-scale)

Output:
    logits: (N, n_classes)  – per-neuron Cosmos region logits
"""

import torch
import torch.nn as nn

from spike_ephys.pt_segmentation.model import (
    WvfEncoder, AcgEncoder, FeatureFusion, _gn,
)


class NeuronMLP(nn.Module):
    """Per-neuron MLP classifier (no spatial context)."""

    def __init__(self, n_classes: int = 11, feat_dim: int = 32):
        super().__init__()
        self.wvf_enc = WvfEncoder(out_dim=feat_dim)
        self.acg_enc = AcgEncoder(out_dim=feat_dim)
        self.fusion = FeatureFusion(feat_dim, feat_dim, feat_dim)
        self.head = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            _gn(feat_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(feat_dim, n_classes),
        )

    def forward(self, p: torch.Tensor, wvf: torch.Tensor,
                acg: torch.Tensor) -> torch.Tensor:
        """Classify each neuron independently.

        Args:
            p:   (N, 3) — ignored, kept for interface compatibility
            wvf: (N, 128)
            acg: (N, 10, 100)

        Returns:
            (N, n_classes) logits
        """
        wvf_feat = self.wvf_enc(wvf)                    # (N, 32)
        acg_feat = self.acg_enc(acg)                     # (N, 32)
        fused = self.fusion(wvf_feat, acg_feat)          # (N, 32)
        return self.head(fused)                          # (N, n_classes)
