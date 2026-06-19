from iblatlas.atlas import AllenAtlas
from iblatlas.genomics import agea
import numpy as np
import pandas as pd
from spike_ephys.config import WAVEMAP_PATH, MULTI_CHANNEL_PATH
from ephys_atlas.data import load_voltage_features
from spike_ephys.config import LOCAL_DATA_PATH
import ibldsp.waveforms
from pathlib import Path
from iblatlas.atlas import BrainAtlas


def load_merfish(level: str = "class"):
    """
    Load merfish and return the volume and ther corresponding atlas
    """
    feasible_levels = ["class", "subclass", "cluster"]
    assert level in feasible_levels, f"level must be one of {feasible_levels}"

    path_merfish = AllenAtlas._get_cache_dir().joinpath("merfish")
    volumes = np.load(path_merfish.joinpath(f"merfish_{level}.npy"))
    labels = np.load(
        path_merfish.joinpath(f"merfish_{level}_labels.npy"), allow_pickle=True
    )

    _, _, atlas = agea.load(label="processed")

    return volumes, labels, atlas


def prepare_neuron_features(atlas: BrainAtlas):
    """
    Prepare neuron features from waveform data and channel locations
    """
    load_path = WAVEMAP_PATH
    uuid_df = pd.read_parquet(load_path)
    multi_wfs = np.load(MULTI_CHANNEL_PATH)

    df_features, _, df_channels, df_probes = load_voltage_features(
        Path(LOCAL_DATA_PATH).joinpath("2025_W27")
    )

    ptps = np.ptp(multi_wfs, axis=1)
    maxCH = np.argmax(ptps, axis=1)
    uuid_df["maxCH"] = maxCH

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
    bc = atlas.bc
    # convert xyz to ijk indices
    ijk = bc.xyz2i(uuid_df[["x", "y", "z"]].values)
    uuid_df["i"] = ijk[:, 0]
    uuid_df["j"] = ijk[:, 1]
    uuid_df["k"] = ijk[:, 2]

    wvf = np.stack(uuid_df["waveform"].values)
    wvf = wvf.reshape(-1, wvf.shape[1], 1)  # make it C=1 for multi-channel processing

    # normalize the waveforms for feature extraction
    rescaled_wfs = (
        wvf / np.max(np.abs(wvf), 1)[:, None, :]
    )  # somatic_wfs/np.abs(np.min(somatic_wfs, 1)[:, None,:])?
    # extract features
    features = ibldsp.waveforms.compute_spike_features(rescaled_wfs)
    GMM_FEATURES = ["tip_val", "trough_time_idx", "trough_val"]
    for feature in GMM_FEATURES:
        uuid_df[feature] = features[feature].squeeze()
