"""
MERFISH-prior GMM encoding model — reference training script.

Fits a region-dependent Gaussian Mixture Model over waveform-morphology
features and couples it to MERFISH cell-type priors, producing a generative
encoder of ephys features given spatial MERFISH cell-type volumes.

Pipeline:
    1. load MERFISH class volumes (smoothed, normalized) + labels
    2. prepare per-unit waveform features (tip_val, trough time/val)
    3. initialize component means/covariances via JS-threshold merging
    4. fit a region-dependent GMM (region_prior.GMM_encode_decode)
    5. fit the MERFISH-coupled GMM encoder (merfish_prior.GMMEncoder)

Features: ["tip_val", "noisy_trough_time_idx", "trough_val"]

Outputs (in --save_dir):
    region_GMM.pkl                 fitted region-dependent GMM
    region_component_weight.npy    region -> component weight matrix
    GMM_merfish.pkl                fitted MERFISH-coupled GMM encoder
    merge_info.pkl                 component-merging metadata (if available)
    X_test_Merfish.npz             held-out test features (with --test_validation)

Usage:
    python resources/models_training_gmm.py --save_dir /path/to/run \\
        --use_new_spike_sorting --test_validation \\
        --merfish_region_map /path/to/merfish_region_map.csv

Optional detailed plots require spike_ephys.GMM_cluster_viz_util (not shipped
with the package); pass --visualize and they are drawn if that module is present.
"""

from iblatlas.atlas import AllenAtlas
from scipy.ndimage import gaussian_filter, map_coordinates
import numpy as np
import pandas as pd
from ephys_atlas.data import load_voltage_features
from pathlib import Path
from spike_ephys.config import LOCAL_DATA_PATH, TRAIN_VAL_TEST_PID_DIR
from iblatlas.genomics import agea
from spike_ephys.gmm.decode_experiment import (
    prepare_unit_features,
    prepare_unit_features_new_ss,
    get_init_mu_conv,
)
from spike_ephys.gmm.merfish_prior import GMMEncoder
from spike_ephys.gmm.region_prior import GMM_encode_decode
import torch
import matplotlib.pyplot as plt
try:
    from spike_ephys.GMM_cluster_viz_util import (
        viz_slice_scatter,
        plot_gmm_overview,
        paired_scatter_plot,
        per_region_paired_scatter_plot,
        vis_merfish_corresponding_wvf,
        per_region_density_plot,
        ll_compare_plot,
    )
except ImportError:
    print("Warning: GMM_cluster_viz_util not found, detailed visualization disabled")
    viz_slice_scatter = plot_gmm_overview = paired_scatter_plot = None
    per_region_paired_scatter_plot = vis_merfish_corresponding_wvf = None
    per_region_density_plot = ll_compare_plot = None
import argparse
import os
import pickle

DEFAULT_MERFISH_REGION_MAP = (
    "/projects/bdeu/hyu12/ephys-atlas/script/gmm_results/merfissh_region_map.csv"
)


def prepare_merfish_region_map(merfish_region_map_file):
    merfish_region_map = pd.read_csv(merfish_region_map_file, index_col=0)
    return merfish_region_map


def loc_xyz_from_maxCH(uuid_df, df_channels):
    pids = np.unique(uuid_df["pid"].values)
    for pid in pids:
        pid_df = uuid_df[uuid_df["pid"] == pid]
        try:
            probe_CH_df = df_channels.loc[pid]
        except:
            print(f"pid {pid} not found in df_channels")
            continue
        neuron_locations = probe_CH_df.loc[pid_df["maxCH"].values]
        uuid_df.loc[uuid_df["pid"] == pid, "x"] = neuron_locations["x"].values
        uuid_df.loc[uuid_df["pid"] == pid, "y"] = neuron_locations["y"].values
        uuid_df.loc[uuid_df["pid"] == pid, "z"] = neuron_locations["z"].values


def main(args=None):
    save_dir = args.save_dir
    os.makedirs(save_dir, exist_ok=True)

    print("Loading MERFISH data...")

    LEVEL = "class"  # 'class'  'neurotransmitter', or 'subclass'
    path_merfish = AllenAtlas._get_cache_dir().joinpath("merfish")
    volumes = np.load(path_merfish.joinpath(f"merfish_{LEVEL}.npy"))
    # remove the non-neuronal classes in volumes
    print(f"Original volumes shape: {volumes.shape}")
    volumes = volumes[:-5, :, :, :]
    # Spatial smoothing (sigma=0.5 voxels) + normalization
    volumes = np.nan_to_num(volumes.astype(np.float32), nan=0.0)
    volumes = np.stack([gaussian_filter(volumes[c], sigma=0.5)
                        for c in range(volumes.shape[0])])
    volumes = volumes / (np.sum(volumes, axis=0, keepdims=True) + 1e-10)
    print(f"Filtered volumes shape: {volumes.shape}")
    labels = np.load(
        path_merfish.joinpath(f"merfish_{LEVEL}_labels.npy"), allow_pickle=True
    )
    labels = labels[:-5]

    df_path = path_merfish.joinpath("classes.pqt")
    df = pd.read_parquet(df_path)

    print("Preparing unit features...")
    if not args.use_new_spike_sorting:
        uuid_df, _ = prepare_unit_features(use_localize=False)
    else:

        uuid_df = prepare_unit_features_new_ss(
            interpolate_trough=args.interpolate_trough,
            upsample_factor=args.upsample_factor,
            add_trough_jitter=not args.no_trough_jitter,
        )

    if args.test_validation:
        train_pid_file = Path(TRAIN_VAL_TEST_PID_DIR).joinpath("train.txt")
        val_pid_file = Path(TRAIN_VAL_TEST_PID_DIR).joinpath("val.txt")
        test_pid_file = Path(TRAIN_VAL_TEST_PID_DIR).joinpath("test.txt")
        with open(train_pid_file, "r") as f:
            train_pids = [line.strip() for line in f]
        with open(val_pid_file, "r") as f:
            val_pids = [line.strip() for line in f]
        with open(test_pid_file, "r") as f:
            test_pids = [line.strip() for line in f]
        # Truncate both sides to 32 chars for robust matching across npz formats.
        train_pids_32 = {p[:32] for p in train_pids}
        val_pids_32 = {p[:32] for p in val_pids}
        test_pids_32 = {p[:32] for p in test_pids}
        uuid_pid_32 = uuid_df["pid"].astype(str).str[:32]
        train_uuid_df = uuid_df[uuid_pid_32.isin(train_pids_32)]
        test_uuid_df = uuid_df[uuid_pid_32.isin(test_pids_32)]
        val_uuid_df = uuid_df[uuid_pid_32.isin(val_pids_32)]
        train_uuid_df = pd.concat(
            [train_uuid_df, val_uuid_df]
        )  # use both the training and validation set for training
        train_uuid_df = train_uuid_df.reset_index(drop=True)
        test_uuid_df = test_uuid_df.reset_index(drop=True)
    else:
        train_uuid_df = uuid_df

    print("Initializing GMM parameters...")
    merged_init_mean, merged_init_cov = get_init_mu_conv(
        train_uuid_df, js_threshold=args.js_threshold,
    )

    # Save merging info for visualization
    if hasattr(get_init_mu_conv, '_last_merge_info'):
        import pickle as _pkl
        with open(save_dir + '/merge_info.pkl', 'wb') as _f:
            _pkl.dump(get_init_mu_conv._last_merge_info, _f)
        print(f"  Saved merge_info.pkl")

    if not args.use_new_spike_sorting:
        df_features, _, df_channels, df_probes = load_voltage_features(
            Path(LOCAL_DATA_PATH).joinpath("2025_W27")
        )
        loc_xyz_from_maxCH(train_uuid_df, df_channels)

        if args.test_validation:
            loc_xyz_from_maxCH(test_uuid_df, df_channels)

    # initialize with region-specific GMM parameters
    not_void_root = train_uuid_df["acnm"].values != "void"
    uniq_regions, uniq_region_indices = np.unique(
        train_uuid_df["acnm"].values[not_void_root], return_inverse=True
    )
    if args.test_validation:
        test_uuid_df = test_uuid_df[test_uuid_df["acnm"] != "void"]
        # map the test acnm to the unique region index
        region_to_idx = {r: i for i, r in enumerate(uniq_regions)}
        test_uuid_df["region_index"] = (
            test_uuid_df["acnm"].map(region_to_idx).fillna(-1).astype(int)
        )

    train_uuid_df.loc[not_void_root, "region_index"] = (
        uniq_region_indices  # only labele the neurons in non-void regions, the rest will be labeled as nan
    )

    train_uuid_df = train_uuid_df.dropna().reset_index(drop=True)

    print("Fitting region-dependent GMM with the training set...")
    GMM_FEATURES = ["tip_val", "noisy_trough_time_idx", "trough_val"]
    region_gmm_encoder = GMM_encode_decode(
        means=merged_init_mean,
        covariances=merged_init_cov,
        n_regions=len(uniq_regions),
    )
    X = train_uuid_df[GMM_FEATURES].values
    L = region_gmm_encoder.fit(
        X,
        train_uuid_df["region_index"].to_numpy(dtype=np.int32),
        n_iter=50,
    )
    # reassign the GMM parameters to the region-dep
    merged_init_mean, merged_init_cov = (
        region_gmm_encoder.means,
        region_gmm_encoder.covariances,
    )

    region_component_weight = region_gmm_encoder.weight
    np.save(save_dir + "/region_component_weight.npy", region_component_weight)
    with open(save_dir + "/region_GMM.pkl", "wb") as f:
        pickle.dump(region_gmm_encoder, f)

    # load the merfish_region_weight
    merfish_region_map = prepare_merfish_region_map(args.merfish_region_map)

    merfish_region_map = merfish_region_map.loc[
        uniq_regions
    ]  # rearrange the merfish_region_map to match the order of uniq_regions
    region_to_gmm = region_component_weight.T
    merfish_to_region = merfish_region_map.values[:, :-5] / merfish_region_map.values[
        :, :-5
    ].sum(
        axis=0, keepdims=True
    )  # normalize the merfish_region_map to get the probability of each region given the merfish cell type
    merfish_to_gmm = merfish_to_region.T @ region_to_gmm
    merfish_to_gmm = merfish_to_gmm / merfish_to_gmm.sum(axis=1, keepdims=True)
    print("Fitting GMM encoder...")
    _, _, atlas = agea.load(label="processed")
    bc = atlas.bc
    # AGEA atlas is at 200um — same resolution as MERFISH volume, no scaling needed

    def _xyz_to_merfish(xyz_m):
        ijk = bc.xyz2i(xyz_m)
        xi, yi, zi = ijk[:, 0], ijk[:, 1], ijk[:, 2]
        # AGEA ijk already at MERFISH volume resolution: vol[xi, zi, yi]
        coords = np.array([xi.astype(float), zi.astype(float), yi.astype(float)])
        coords[0] = np.clip(coords[0], 0, volumes.shape[1] - 1)
        coords[1] = np.clip(coords[1], 0, volumes.shape[2] - 1)
        coords[2] = np.clip(coords[2], 0, volumes.shape[3] - 1)
        return np.stack([map_coordinates(volumes[c], coords, order=1, mode='nearest')
                         for c in range(volumes.shape[0])])

    volumes_at_neurons = _xyz_to_merfish(train_uuid_df[["x", "y", "z"]].values)

    gmm_encoder = GMMEncoder(
        merged_init_mean,
        merged_init_cov,
        n_classes=volumes.shape[0],
        weight_init=merfish_to_gmm.T,
    )

    # X = train_uuid_df[GMM_FEATURES].values
    L = gmm_encoder.fit(X, volumes_at_neurons.T)

    responsibilities = gmm_encoder.Phi(
        X, torch.tensor(volumes_at_neurons.T, dtype=torch.float32)
    )
    assign = gmm_encoder.get_component_assignment(
        X, torch.tensor(volumes_at_neurons.T, dtype=torch.float32)
    )
    train_uuid_df["GMM_cluster"] = assign
    n_clusters = responsibilities.shape[1]

    # save the fitted Merfish model
    with open(save_dir + "/GMM_merfish.pkl", "wb") as f:
        pickle.dump(gmm_encoder, f)

    # save the test data
    if args.test_validation:
        X_test = test_uuid_df[GMM_FEATURES].values
        X_test_waveforms = test_uuid_df["waveform"].values
        X_test_region = test_uuid_df["region_index"].values
        ijk_test = bc.xyz2i(test_uuid_df[["x", "y", "z"]].values)
        X_test_Merfish = _xyz_to_merfish(test_uuid_df[["x", "y", "z"]].values)
        np.savez(
            save_dir + "/X_test_Merfish.npz",
            X_test_Merfish=X_test_Merfish,
            X_test_waveforms=X_test_waveforms,
            ijk_test=ijk_test,
            X_test=X_test,
            X_test_region=X_test_region,
        )

    if not args.visualize:
        print("Done. (skipping plots; pass --visualize to draw them)")
        return

    print("Generating plots...")

    # Compute shared bin edges across all components
    all_vals = responsibilities.ravel()
    bins = np.linspace(all_vals.min(), all_vals.max(), 51)  # 30 bins total

    fig, axs = plt.subplots(n_clusters, 1, figsize=(6, 24), sharex=True)

    for i in range(n_clusters):
        axs[i].hist(responsibilities[:, i], bins=bins, color="C0", alpha=0.7)
        axs[i].set_title(f"Responsibilities for GMM Component {i}")
        axs[i].set_ylabel("Count")
    axs[-1].set_xlim([0, 1])
    axs[-1].set_xlabel("Responsibility Value")
    plt.tight_layout()
    plt.savefig(save_dir + "/GMM_responsibilities_hist.png", dpi=300)
    plt.close()

    # Detailed GMM/MERFISH plots require the optional viz utilities.
    if plot_gmm_overview is None:
        print("GMM_cluster_viz_util unavailable — skipping detailed GMM plots.")
        return

    # plot GMM weight map across celltypes across brain regions
    train_uuid_df["GMM_cluster"] = train_uuid_df["GMM_cluster"].astype("category")
    fig, axes = plot_gmm_overview(
        gmm_encoder,
        df,
        train_uuid_df,
        save_dir=save_dir,
        save_name="GMM_overview.png",
    )
    plt.close()

    # plot merfish corresponding wvf
    fig, axes = vis_merfish_corresponding_wvf(
        gmm_encoder,
        df,
        train_uuid_df,
        save_dir=save_dir,
        save_name="GMM_merfish_corresponding_wvf.png",
    )
    plt.close()

    # paired scatter plot
    paired_scatter_plot(
        train_uuid_df,
        feature_list=["tip_val", "noisy_trough_time_idx", "trough_val"],
        save_dir=save_dir,
        save_name="GMM_scatter_plot.png",
    )
    plt.close()

    # per-region scatter plots
    per_region_paired_scatter_plot(
        train_uuid_df,
        feature_list=["tip_val", "noisy_trough_time_idx", "trough_val"],
        save_dir=save_dir,
        save_name="GMM_scatter_plot.png",
    )
    plt.close()

    # visualize the feature distribution of each region overlayed by the modeled density
    per_region_density_plot(
        gmm_encoder,
        region_gmm_encoder,
        X_test,
        X_test_region,
        X_test_Merfish,
        uniq_regions,
        gmm_features=["tip_val", "noisy_trough_time_idx", "trough_val"],
        save_dir=save_dir,
    )
    plt.close()

    # compare the log-likelihood of the test data under the merfish GMM and region GMM
    ll_compare_plot(
        gmm_encoder,
        region_gmm_encoder,
        X_test,
        X_test_region,
        X_test_Merfish,
        uniq_regions,
        save_dir=save_dir,
    )
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fit GMM encoding model to MERFISH data and visualize results."
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="./gmm_results",
        help="Directory to save the fitted models (and optional plots).",
    )
    parser.add_argument(
        "--use_new_spike_sorting",
        action="store_true",
        help="Whether to use the new spike sorting results shared by Alon.",
    )
    parser.add_argument(
        "--merfish_region_map",
        type=str,
        default=DEFAULT_MERFISH_REGION_MAP,
        help="Path to the MERFISH region map CSV file.",
    )
    parser.add_argument(
        "--test_validation",
        action="store_true",
        default=False,
        help="Whether to train on the training+val set and hold out the test set.",
    )
    parser.add_argument(
        "--js_threshold",
        type=float,
        default=0.2,
        help="JS-divergence threshold for cluster merging in get_init_mu_conv.",
    )
    parser.add_argument(
        "--interpolate_trough",
        action="store_true",
        help="Use FFT-upsampled trough extraction (sub-sample precision).",
    )
    parser.add_argument(
        "--upsample_factor",
        type=int,
        default=10,
        help="Upsampling factor for trough interpolation (default 10).",
    )
    parser.add_argument(
        "--no_trough_jitter",
        action="store_true",
        help="Skip Gaussian jitter on trough_time_idx (use raw float).",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        help="Draw diagnostic plots after fitting (needs GMM_cluster_viz_util for the detailed ones).",
    )

    args = parser.parse_args()
    main(args)
