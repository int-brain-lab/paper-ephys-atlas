"""Candidate ephys landmarks picked from the gradient (edges) volume, displayed as in the landmarks figure c, d.

The candidates were chosen by ranking every Beryl region interface by the median edge strength of its voxels, the
number of probes crossing both regions and the largest single-feature contrast (Cohen's d) between the two regions
on those probes. Interfaces whose probe contrast is the hippocampus / thalamus edge already shown in `landmarks.py`
(LH, APN/NOT, SNr/MRN) were left out.

One figure per landmark and feature: edge-strength sagittal slice with the regions outlined | feature sagittal slice
with the probe trajectories | the nearest probes sorted by AP, aligned on the region boundary. LFP landmarks are shown
both with the band power and its band power ratio (BPR).
A second set (`VERTICAL_CANDIDATES`) is ranked on the dorsoventral component of the gradient only, ie the contrast a
vertical probe sees, using only interfaces between vertically stacked voxels; its left slice shows that DV gradient.
Channel coordinates (``--coordinates``): ``released`` as in the feature release, or ``realigned``: every displayed
probe is re-aligned on the fly along its histology track (`landmarks.realign_channels`, pinned model), without review.
The probe selection always uses the released coordinates, so both variants show the same probes.
Exploratory: writes `{date}_landmark_{regions}_{feature}[_realigned].png` / `.pdf` under ~/Documents/figures.
"""
# %%
import argparse
from pathlib import Path

import ephysatlas.anatomy
import ephysatlas.edges
import ibl_style.style
import matplotlib.pyplot as plt
import numpy as np
import scipy.ndimage

import _parent  # noqa: F401  (puts scripts/figures on sys.path)
import landmarks as lm

CANDIDATES = [  # (regions, features, n probes)
    (["SCs", "SCm"], ["psd_gamma", "psd_gamma_bpr"], 14),  # superficial / deep superior colliculus
    (["LP", "APN"], ["rms_ap"], 14),  # thalamus / pretectum
    (["MOp", "CP"], ["psd_alpha", "psd_alpha_bpr"], 14),  # motor cortex / striatum, across the white matter
    (["EPd", "CP"], ["psd_gamma", "psd_gamma_bpr"], 14),  # striatum / endopiriform nucleus
    # (["AIv", "PIR"], ["rms_lf", "rms_lf_bpr"], 11),  # insular / piriform cortex, alternative to EPd / CP
]
VERTICAL_CANDIDATES = [
    (["LP", "PO"], ["psd_theta", "psd_theta_bpr"], 14),  # dorsal / ventral thalamus
    (["SI", "OT"], ["psd_alpha", "psd_alpha_bpr"], 14),  # substantia innominata / olfactory tubercle
    (["PARN", "MV"], ["rms_ap"], 10),  # parvicellular reticular / medial vestibular nucleus
]
DATE = "2026-11-19"
OUT_DIR = Path.home().joinpath("Documents", "figures")
EDGE_X, TOP, ROW_H = 8, 10, 62  # mm
lm.LABELS["feature_rename"].update({
    "psd_gamma": "Gamma-band Power (dB)", "psd_gamma_bpr": "Gamma-band BPR (dB)",
    "psd_alpha": "Alpha-band Power (dB)", "psd_alpha_bpr": "Alpha-band BPR (dB)",
    "psd_theta": "Theta-band Power (dB)", "psd_theta_bpr": "Theta-band BPR (dB)", "rms_ap": "RMS AP (dB)", "rms_lf": "RMS LF (dB)", "rms_lf_bpr": "RMS LF BPR (dB)"})
lm.LABELS["landmark_title"] = "{regions} - {feature}"
EDGE_TITLE = "Ephys {kind}Gradient, sagittal {ml:.1f} mm"


def vertical_edge_strength(pcs, valid, res_um, sigma_um=100, erode_um=100):
    """Median across PCs of |d PC / d DV| per mm, smoothed and eroded as in `ephysatlas.edges.edge_strength`.

    Parameters
    ----------
    pcs : numpy.ndarray
        (AP, ML, DV, k) whitened PCs.
    valid : numpy.ndarray
        (AP, ML, DV) bool mask of voxels with data.
    res_um : float
        Voxel size in um.
    sigma_um, erode_um : float
        Gaussian smoothing sigma and mask erosion, in um.

    Returns
    -------
    numpy.ndarray
        (AP, ML, DV) float32, NaN outside the eroded mask.
    """
    sigma = sigma_um / res_um
    weight = np.maximum(scipy.ndimage.gaussian_filter(valid.astype(np.float32), sigma), 1e-3)
    inner = scipy.ndimage.binary_erosion(valid, iterations=round(erode_um / res_um))
    magnitudes = np.stack([
        np.abs(np.gradient(scipy.ndimage.gaussian_filter(np.nan_to_num(pcs[..., c]), sigma) / weight,
                           res_um / 1e3, axis=2))[inner] for c in range(pcs.shape[-1])], axis=1)
    edges = np.full(valid.shape, np.nan, dtype=np.float32)
    edges[inner] = np.median(magnitudes, axis=1)
    return edges


def plot_candidate(atlas, df, df_sel, edges, vmax_edges, regions, feature, n_probes, kind=""):
    """One-row figure: edge-strength slice | feature slice with trajectories | nearest probes sorted by AP."""
    lm.LANDMARKS = {"a": (regions, feature, n_probes)}
    lm.LAYOUT = {"a": (EDGE_X + lm.SLICE_W + 6, TOP, lm.FIG_W - EDGE_X - lm.SLICE_W - 8, 44)}
    fig = plt.figure(figsize=(lm.FIG_W * lm.MM, lm.FIG_H * lm.MM))
    lm.plot_landmark(fig, "a", atlas, df, df_sel)
    _, ml, _ = lm.region_centroid(atlas, df_sel, regions[0])  # same slice as `plot_landmark`
    aspect = np.ptp(lm.plane_extent(atlas, 0)[:2]) / np.ptp(lm.plane_extent(atlas, 0)[2:])
    ax = lm.axes_mm(fig, EDGE_X, TOP, lm.SLICE_W, lm.SLICE_W / aspect)
    lm.show_slice(ax, atlas, lm.slice_2d(atlas, edges, ml, 0), 0, cmap="bone", vmin=0, vmax=vmax_edges)
    lm.overlay_region_boundary(ax, atlas, regions, ml, axis=0, color="tab:red")
    ax.set_title(EDGE_TITLE.format(kind=kind, ml=ml * 1e3))
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--coordinates", choices=("released", "realigned"), default="released",
                        help="channel coordinates of the probes (see `landmarks.py`)")
    args = parser.parse_args()
    suffix = "_realigned" if args.coordinates == "realigned" else ""
    lm.download_data()
    ibl_style.style.figure_style()
    lm.FIG_H = ROW_H + TOP - 6
    atlas = ephysatlas.anatomy.ClassifierAtlas(res_um=50)
    pca = ephysatlas.edges.load_whitened_pcs(lm.VOLUME_FILE, atlas)
    edges = ephysatlas.edges.edge_strength(pca["pcs"], pca["valid"], pca["res_um"], sigma_um=2 * pca["res_um"])
    edges_dv = vertical_edge_strength(pca["pcs"], pca["valid"], pca["res_um"])
    df_sel = lm.load_channel_dataframe()
    df = df_sel
    if args.coordinates == "realigned":  # every probe shown in any candidate figure
        pids = {pid for regions, _, n_probes in CANDIDATES + VERTICAL_CANDIDATES
                for pid in lm.select_probes(atlas, df_sel, regions, *lm.region_centroid(atlas, df_sel, regions[0]), n_probes)}
        df = lm.apply_realignment(df_sel, sorted(pids))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for candidates, vol, kind, tag in [(CANDIDATES, edges, "", ""), (VERTICAL_CANDIDATES, edges_dv, "DV ", "dv_")]:
        for regions, features, n_probes in candidates:
            for feature in features:
                fig = plot_candidate(atlas, df, df_sel, vol, np.nanpercentile(vol, 99), regions, feature, n_probes, kind)
                for ext in ("png", "pdf"):
                    fig.savefig(OUT_DIR.joinpath(f"{DATE}_landmark_{tag}{'-'.join(regions)}_{feature}{suffix}.{ext}"), dpi=300)
                plt.close(fig)
