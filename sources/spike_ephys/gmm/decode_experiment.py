import pandas as pd
import scipy.signal
import spike_ephys.utils.waveform_feature as waveform_feature_util
import ibldsp.waveforms
from ibldsp.waveforms import get_array_peak, invert_peak_waveform
from sklearn.mixture import GaussianMixture
from iblatlas.atlas import BrainRegions, AllenAtlas
from spike_ephys.gmm.region_prior import GMM_encode_decode
from spike_ephys.gmm.region_prior import make_neighbor_multi_wfs_input
from spike_ephys.config import (
    WAVEMAP_PATH,
    MULTI_CHANNEL_PATH,
    GEOM_PATH,
    ALON_WVF_PATH,
)
import numpy as np
import networkx as nx

GMM_FEATURES = ["tip_val", "noisy_trough_time_idx", "trough_val"]


def prepare_unit_features(
    somatic_only: bool = True,
    load_path: str = WAVEMAP_PATH,
    multi_ch_path: str = MULTI_CHANNEL_PATH,
    use_localize: bool = True,
) -> pd.DataFrame:
    """
    prepare the unit features for GMM fitting
    somatic_only: whether to only use somatic waveforms
    load_path: path to the waveform data
    multi_ch_path: path to the multi-channel waveform data for localization
    return:
        feature_df: dataframe containing the features for GMM fitting
        geom: geometry of the probes
    """
    print("Loading waveform data...")
    br = BrainRegions()
    uuid_df = pd.read_parquet(load_path)
    multi_wfs = np.load(MULTI_CHANNEL_PATH)
    print(f"Total number of waveforms: {len(uuid_df)}")

    # check whether a waveform is somatic or not based on the waveform shape
    if somatic_only:
        issomatic = (
            waveform_feature_util.check_multi_wfs_somatic(uuid_df["waveform"].values)
            == 1
        )
        uuid_df = uuid_df[issomatic].reset_index(drop=True)
        multi_wfs = multi_wfs[issomatic]
        assert len(uuid_df) == len(multi_wfs)
        print(f"Number of somatic waveforms: {len(uuid_df)}")
    wvf = np.stack(uuid_df["waveform"].values)
    wvf = wvf.reshape(-1, wvf.shape[1], 1)  # make it C=1 for multi-channel processing
    # normalize the waveforms for feature extraction
    rescaled_wfs = (
        wvf / np.max(np.abs(wvf), 1)[:, None, :]
    )  # somatic_wfs/np.abs(np.min(somatic_wfs, 1)[:, None,:])?

    # map the brain region acronyms from Allen to Cosmos
    regions = br.id2acronym(
        br.remap(
            br.acronym2id(uuid_df["acnm"]), source_map="Allen", target_map="Cosmos"
        )
    )
    region_df = pd.DataFrame({"acnm": regions})
    feature_df = extract_manual_features(rescaled_wfs)

    feature_df = pd.concat(
        [uuid_df.loc[:, ["uuid", "pid"]], feature_df, region_df],
        axis=1,
    )
    feature_df["noisy_trough_time_idx"] = waveform_feature_util.peak_time_add_noise(
        feature_df["trough_time_idx"], feature_df["trough_val"]
    )

    print("Localizing waveforms from multi-channel templates...")

    # localize the waveforms to get x,y coordinates
    geom = np.load(GEOM_PATH)

    if use_localize:
        from dartsort.localize import localize_util
        loc = localize_util.localize_waveforms(multi_wfs, geom)
        feature_df["loc_depth"] = loc[
            "z_abs"
        ]  # add the localized depth for neighbour waveform selection later
    else:
        maxCH = np.argmax(np.ptp(multi_wfs, axis=1), axis=1)
        feature_df["maxCH"] = maxCH
        feature_df["loc_depth"] = geom[maxCH, 1]  # use max channel depth as loc_depth
    feature_df["waveform"] = uuid_df[
        "waveform"
    ].values  # keep the waveform for later use
    return feature_df, geom


def prepare_unit_features_new_ss(
    somatic_only: bool = True,
    load_path: str = ALON_WVF_PATH,
    interpolate_trough: bool = False,
    upsample_factor: int = 10,
    add_trough_jitter: bool = True,
) -> pd.DataFrame:
    """
    prepare the unit features for GMM fitting using the new spike sorting results
    somatic_only: whether to only use somatic waveforms
    load_path: path to the waveform data
    return:
        feature_df: dataframe containing the features for GMM fitting
    """
    print("Loading waveform data...")
    br = BrainRegions()
    brain_atlas = AllenAtlas(25)
    data = np.load(load_path)
    labels = data["label"]
    pids = data["pid"]
    wvf = data["waveforms"]
    xyz = data["xyz"]

    print(f"Getting the max channel waveforms...")
    # get the maxCH waveform for each unit
    max_CH = np.argmax(np.ptp(wvf, axis=2), axis=1)
    wvf = wvf[np.arange(len(wvf)), max_CH, :]

    print("Aligning the waveforms to the peak...")
    # alignment uses argmax(|wvf|) (waveform_feature.py:250), sign-independent.
    # Peak lands at index peak_T=42 by construction.
    PEAK_T = 42
    wvf = waveform_feature_util.align_singleCH_spikes(wvf[:, :-7], peak_T=PEAK_T)

    # Drop waveforms that failed alignment (all zeros => no valid peak amplitude)
    wvf_max_abs = np.max(np.abs(wvf), axis=1)
    align_ok = wvf_max_abs > 0
    n_align_failed = (~align_ok).sum()
    if n_align_failed:
        print(f"  Dropped {n_align_failed} waveforms that failed alignment")
        labels = labels[align_ok]
        pids = pids[align_ok]
        wvf = wvf[align_ok]
        xyz = xyz[align_ok]

    print("Dropping axonal-shaped waveforms (positive peak at aligned index)...")
    # axonal-shaped: largest deflection is positive at the aligned peak index
    keep_mask = wvf[:, PEAK_T] <= 0
    n_drop = (~keep_mask).sum()
    print(f"  Dropped {n_drop} / {len(wvf)} waveforms ({(n_drop/len(wvf))*100:.1f}%)")
    labels = labels[keep_mask]
    pids = pids[keep_mask]
    wvf = wvf[keep_mask]
    xyz = xyz[keep_mask]

    print("Finding the somatic waveforms only...")
    # check on aligned + sign-corrected waveforms
    if somatic_only:
        issomatic = waveform_feature_util.check_multi_wfs_somatic(wvf) == 1
        print(f"Number of somatic waveforms: {np.sum(issomatic)}")
    else:
        issomatic = np.ones(len(wvf), dtype=bool)

    print("Filtering out invalid waveforms, and only keeping label 1...")
    valid_idx = (labels == 1) & issomatic
    labels = labels[valid_idx]
    pids = pids[valid_idx]
    wvf = wvf[valid_idx]
    xyz = xyz[valid_idx]

    # Pad on the right with edge value so ibldsp.compute_spike_features.recovery_point
    # has room past the post-peak trough (off-by-one bug in ibldsp at line 513).
    PAD_R = 8
    wvf = np.pad(wvf, ((0, 0), (0, PAD_R)), mode="edge")

    wvf = wvf.reshape(-1, wvf.shape[1], 1)  # make it C=1 for multi-channel processing

    # normalize the waveforms for feature extraction
    rescaled_wfs = (
        wvf / np.max(np.abs(wvf), 1)[:, None, :]
    )

    # map the xyz to Cosmos brain regions
    brain_regions = brain_atlas.regions.get(
        brain_atlas.get_labels(xyz)
    )  # get the brain region information from the xyz coordinates
    regions = br.id2acronym(
        br.remap(brain_regions["id"], source_map="Allen", target_map="Cosmos")
    )

    region_df = pd.DataFrame({"acnm": regions})
    if interpolate_trough:
        feature_df = extract_manual_features_interp(
            rescaled_wfs, upsample_factor=upsample_factor
        )
    else:
        feature_df = extract_manual_features(rescaled_wfs)

    feature_df = pd.concat(
        [pd.DataFrame({"pid": pids}), feature_df, region_df],
        axis=1,
    )
    feature_df["x"] = xyz[:, 0]
    feature_df["y"] = xyz[:, 1]
    feature_df["z"] = xyz[:, 2]
    feature_df["waveform"] = list(
        rescaled_wfs[:, :, 0]
    )  # keep the waveform for later use
    if add_trough_jitter:
        feature_df["noisy_trough_time_idx"] = waveform_feature_util.peak_time_add_noise(
            feature_df["trough_time_idx"], feature_df["trough_val"]
        )
    else:
        feature_df["noisy_trough_time_idx"] = feature_df["trough_time_idx"].astype(float)

    return feature_df


def extract_manual_features(wvf: np.ndarray) -> pd.DataFrame:
    # extract features
    features = ibldsp.waveforms.compute_spike_features(wvf)
    feature_df = features[["tip_time_idx", "tip_val", "trough_time_idx", "trough_val"]]
    return feature_df


def extract_manual_features_interp(
    wvf: np.ndarray,
    upsample_factor: int = 10,
    fs: int = 30000,
) -> pd.DataFrame:
    """
    Same 4 cols as extract_manual_features, but trough_time_idx (float, in
    original-sample units) and trough_val are recomputed from FFT-upsampled
    peak-channel waveforms for sub-sample precision.
    """
    features = ibldsp.waveforms.compute_spike_features(wvf, fs=fs)
    arr_peak = get_array_peak(wvf, features)                    # (N, T)
    arr_peak_inv, features = invert_peak_waveform(arr_peak.copy(), features)
    N, T = arr_peak_inv.shape
    K = int(upsample_factor)
    arr_up = scipy.signal.resample(arr_peak_inv, T * K, axis=1)  # (N, T*K)
    peak_idx_up = (features["peak_time_idx"].to_numpy() * K).astype(int)
    col = np.arange(T * K)[None, :]
    post_mask = col > peak_idx_up[:, None]
    masked = np.where(post_mask, arr_up, -np.inf)
    trough_idx_up = np.argmax(masked, axis=1)
    trough_val_inv = arr_up[np.arange(N), trough_idx_up]
    invert_sign = features["invert_sign_peak"].to_numpy()
    feature_df = features[["tip_time_idx", "tip_val", "trough_time_idx", "trough_val"]].copy()
    feature_df["trough_time_idx"] = trough_idx_up / K
    feature_df["trough_val"] = trough_val_inv * invert_sign
    return feature_df


def get_init_mu_conv(
    feature_df: pd.DataFrame,
    js_threshold: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    """
    get the initial mean and covariance for GMM fitting based on manual clustering.
    js_threshold: clusters with pairwise JS divergence below this are merged into
        one component. Lower → more components retained; higher → more aggressive merging.
    return:
        merged_init_mean: the initial mean for GMM fitting
        merged_init_cov: the initial covariance for GMM fitting
    """
    # manually split the clusters based on thresholding
    manual_sub_clu_labels = np.zeros(len(feature_df))
    peakLoc1 = feature_df["tip_time_idx"].values
    peakVal1 = feature_df["tip_val"].values
    peakLoc2 = feature_df["trough_time_idx"].values
    # peakVal2 = feature_df['trough_val'].values

    manual_sub_clu_labels[(peakLoc2 > 53) & (peakVal1 > 0.15)] = 0
    manual_sub_clu_labels[(peakLoc2 > 53) & (peakLoc1 > 33) & (peakVal1 < 0.15)] = 1
    manual_sub_clu_labels[(peakLoc2 > 53) & (peakLoc1 < 33) & (peakVal1 < 0.15)] = 2

    manual_sub_clu_labels[(peakLoc2 < 53) & (peakVal1 > 0.15)] = 3
    manual_sub_clu_labels[(peakLoc2 < 53) & (peakLoc1 > 33) & (peakVal1 < 0.15)] = 4
    manual_sub_clu_labels[(peakLoc2 < 53) & (peakLoc1 < 33) & (peakVal1 < 0.15)] = 5

    feature_df["manual_cluster"] = manual_sub_clu_labels

    # fit the GMM model within each brain region with mean and covariance initialized from the manual clustering
    initial_centroid_df = feature_df.groupby("manual_cluster").mean(numeric_only=True)
    uniq_regions, uniq_region_indeces = np.unique(
        feature_df["acnm"].values, return_inverse=True
    )

    print(f"Fitting GMM for {len(uniq_regions)} brain regions...")

    all_means = []
    all_covariances = []
    feature_df["init_cluster"] = [0] * len(feature_df)

    n_component = 6  # number of initial clusters per brain region
    for idx in range(len(uniq_regions)):  # exclude void
        if uniq_regions[idx] == "void":
            continue
        BR_idx = feature_df["acnm"] == uniq_regions[idx]
        X = feature_df.loc[BR_idx, GMM_FEATURES].values
        gm = GaussianMixture(
            n_components=n_component,
            random_state=0,
            means_init=initial_centroid_df[GMM_FEATURES].values,
        ).fit(X)
        all_means.append(gm.means_)
        all_covariances.append(gm.covariances_)
        feature_df.loc[BR_idx, ["init_cluster"]] = (
            gm.predict(X)[:, None] + idx * n_component
        )

    all_means = np.concatenate(all_means, 0)
    all_covariances = np.concatenate(all_covariances, 0)

    n = len(all_means)
    print(f"Total number of clusters before merging: {n}")
    # merge the clusters that are too similar based on the JS entropy
    JS_divergence_all = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            mu1 = all_means[i]
            mu2 = all_means[j]
            cov1 = all_covariances[i]
            cov2 = all_covariances[j]
            JS_divergence_all[i][j] = waveform_feature_util.multivariate_gaussian_JS(
                mu1, mu2, cov1, cov2
            )

    JS_th = js_threshold
    similar_gaussian = np.where(JS_divergence_all < JS_th)
    idx = np.where(similar_gaussian[0] < similar_gaussian[1])[0]
    connected_components = np.zeros((n, n))
    connected_components[similar_gaussian[0][idx], similar_gaussian[1][idx]] = 1
    connected_components[similar_gaussian[1][idx], similar_gaussian[0][idx]] = 1
    g = nx.Graph(incoming_graph_data=connected_components)
    d = list(nx.connected_components(g))

    merged_init_mean = []
    merged_init_cov = []
    merge_map = {}  # track which original clusters merged into which final cluster
    final_idx = 0
    for i in range(len(d)):
        idx = []
        for j in d[i]:
            idx.append(np.where(feature_df["init_cluster"].values == j)[0])
        idx = np.concatenate(idx)
        if len(idx) > 30:
            X = feature_df.loc[idx, GMM_FEATURES].values
            clus_mean = np.mean(X, axis=0)
            clus_cov = np.cov(X, rowvar=0)
            merged_init_mean.append(clus_mean[None, :])
            merged_init_cov.append(clus_cov[None, :, :])
            merge_map[final_idx] = list(d[i])
            final_idx += 1

    merged_init_mean = np.concatenate(merged_init_mean, 0)
    merged_init_cov = np.concatenate(merged_init_cov, 0)
    print(f"Total number of clusters after merging: {len(merged_init_mean)}")

    # Store merging info for visualization
    get_init_mu_conv._last_merge_info = {
        'JS_divergence': JS_divergence_all,
        'JS_threshold': JS_th,
        'connected_components': d,
        'merge_map': merge_map,
        'n_before': n,
        'n_after': len(merged_init_mean),
    }

    return merged_init_mean, merged_init_cov


def safe_stack_features(items, name="all_features", expected_cols=3):
    valid = []
    bad_shapes = []
    for i, arr in enumerate(items):
        if arr is None or len(arr) == 0:
            continue  # skip empty
        a = np.asarray(arr)
        if a.ndim == 1:
            # (3,) → (1,3)
            if a.size == expected_cols:
                a = a.reshape(1, expected_cols)
            else:
                bad_shapes.append((i, a.shape))
                continue
        elif a.ndim == 2 and a.shape[1] != expected_cols:
            bad_shapes.append((i, a.shape))
            continue
        valid.append(a)

    if not valid:
        return np.empty((0, expected_cols))
    if bad_shapes:
        print(
            f"⚠️ Skipped malformed entries in {name}: {bad_shapes[:5]} (showing first 5)"
        )
    return np.concatenate(valid, axis=0)


def safe_concat_1d(items, name="all_channels", dtype=int):
    valid = []
    for arr in items:
        if arr is None or len(arr) == 0:
            continue
        a = np.asarray(arr)
        if a.ndim == 0:
            a = a.reshape(1)
        elif a.ndim > 1:
            a = a.ravel()
        valid.append(a.astype(dtype, copy=False))
    return np.concatenate(valid, axis=0) if valid else np.empty((0,), dtype=dtype)


def create_neighbors_for_all_pids(features_df, geom, neighbor_range=100):
    """
    create the multi-channel waveform feature input for all pids in the features_df
    neighbor_range: the range (in um) to select neighboring channels
    return:
        all_features: the multi-channel waveform feature input for all pids
        all_channels: the channel index corresponding to each row in all_features, unique across probes
        all_orig_channels: the original channel index corresponding to each row in all_features, not unique across probes
        all_pids: the pid corresponding to each row in all_features
    """
    unique_pids = features_df["pid"].unique()
    n = 0
    all_features = []
    all_channels = []
    all_orig_channels = []
    all_pids = []
    channel_pid_dict = {}
    print(f"Creating neighbor waveform features for {len(unique_pids)} probes...")
    for pid in unique_pids:
        for i in range(n, n + 384):
            channel_pid_dict[i] = (i - n, pid)
        pid_df = features_df[features_df["pid"] == pid]
        X = pid_df[GMM_FEATURES].values
        z = pid_df["loc_depth"].values
        probe_depth = geom[:, 1]
        multi_feature_input, channel_idx = make_neighbor_multi_wfs_input(
            X, z, probe_depth, neighbor_range=neighbor_range
        )
        all_features.append(multi_feature_input)
        all_channels.append(
            channel_idx + n
        )  # add n to make the channel index unique across probes
        all_orig_channels.append(channel_idx)
        all_pids.append([pid] * len(channel_idx))
        n += 384
    print("Done creating neighbor waveform features.")
    all_features = safe_stack_features(all_features, "all_features", 3)
    all_channels = safe_concat_1d(all_channels, "all_channels", int)
    all_orig_channels = safe_concat_1d(all_orig_channels, "all_orig_channels", int)
    all_pids = np.concatenate(all_pids)
    return all_features, all_channels, all_orig_channels, all_pids, channel_pid_dict


class GMM_weight_generator:
    """
    generate the GMM weight matrix for all channels across multiple probes
    """

    def __init__(self, neighbor_range=100):
        self.feature_df, self.geom = prepare_unit_features(
            somatic_only=True,
            load_path=WAVEMAP_PATH,
            multi_ch_path=MULTI_CHANNEL_PATH,
        )
        (
            self.all_features,
            self.all_channels,
            all_orig_channels,
            all_pids,
            self.channel_pid_dict,
        ) = create_neighbors_for_all_pids(
            self.feature_df, self.geom, neighbor_range=neighbor_range
        )

    def get_weight_df(self, train_pids):
        not_void_root = self.feature_df["acnm"].values != "void"
        uniq_regions, uniq_region_indices = np.unique(
            self.feature_df["acnm"].values[not_void_root], return_inverse=True
        )
        self.feature_df.loc[not_void_root, "region_index"] = (
            uniq_region_indices  # only labele the neurons in non-void regions, the rest will be labeled as nan
        )

        # split the data into training and testing sets based on pids
        self.train_df = (
            self.feature_df[self.feature_df["pid"].isin(train_pids)]
            .dropna()
            .reset_index(drop=True)
        )

        print("Initializing GMM with mean and covariance...")
        merged_init_mean, merged_init_cov = get_init_mu_conv(self.train_df)
        print("Fitting GMM with the training set...")
        self.gmm_encoder = GMM_encode_decode(
            means=merged_init_mean,
            covariances=merged_init_cov,
            n_regions=len(uniq_regions),
        )
        X_all = self.train_df.loc[:, GMM_FEATURES].values
        L = self.gmm_encoder.fit(
            X_all,
            self.train_df["region_index"].to_numpy(dtype=np.int64),
            n_iter=50,
        )
        print("Done fitting GMM. Now generating weight matrix for all channels...")
        components_weight = self.gmm_encoder.compute_weight_matrix(
            self.all_features,
            self.all_channels,
            len(self.feature_df["pid"].unique()) * 384,
        )
        weight_df = pd.DataFrame(components_weight)
        weight_df["pid"] = weight_df.index.map(lambda x: self.channel_pid_dict[x][1])
        weight_df["channel"] = weight_df.index.map(
            lambda x: self.channel_pid_dict[x][0]
        )
        weight_df = weight_df.set_index(["pid", "channel"])
        return weight_df
