##
from ephys_atlas.plots import plot_probe_rect2
import matplotlib.pyplot as plt
from ephys_atlas.data import load_voltage_features
from ephys_atlas.plots import figure_features_chspace
from ephys_atlas.outliers import kde_proba_1pid
import numpy as np
from pathlib import Path
from one.api import ONE
import ephys_atlas.data
from ephys_atlas.data import load_voltage_features
from ephys_atlas.features import voltage_features_set

# LABEL :  2024_W04, 2023_W51_autism

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
local_save_fig = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_04June2025')
local_save_data = local_save_fig.joinpath('data')
# one = ONE(base_url="https://alyx.internationalbrainlab.org", mode="local")
one = ONE()

DOWNLOAD = False
mapping = 'Beryl'
features = voltage_features_set()

## ---- BASELINE DATA ----
label = "2024_W04"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping) # df_clusters, df_channels, df_probes

## ---- AUTISM DATA ----
label = "2023_W51_autism"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage_test, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping) # df_clusters, df_channels, df_probes

##
# -- Check that features are in df columns
features = sorted(list(set(df_voltage.columns).intersection(set(features))))

##
df_pids = (df_voltage_test.copy().reset_index())
pids = df_pids['pid'].unique()

skip_pids = np.array([])
count_start = 0
pids_skip = pids[count_start:]

df_base = df_voltage.copy()
list_pidoutlier = list()

for count, pid in enumerate(pids_skip):
    try:
        print(f'{count+count_start} / {len(pids)-1}')
        # Take PID into new DF
        idx = df_voltage_test[df_voltage_test['pids'] == pid].index
        df_new = df_voltage_test.loc[idx].copy()

        # Compute outlier score
        df_save, dictout = kde_proba_1pid(df_base, df_new, features, mapping)

        if df_save['has_outliers'].sum() > 0:
            list_pidoutlier.append(pid)

            # Save
            df_save.to_parquet(local_save_data.joinpath(f'{pid}_df_save.pqt'))
            np.save(local_save_data.joinpath(f'{pid}_dictout.npy'), dictout)

            # Plot
            pid_ch_df = df_save.copy()
            # Create numpy array of xy um (only 2D for plotting)
            xy = pid_ch_df[['lateral_um', 'axial_um']].to_numpy()
            # Plot
            fig, axs = figure_features_chspace(pid_ch_df, [s + '_extremes' for s in features], xy, pid=pid, mapping=mapping,
                                               plot_rect=plot_probe_rect2)
            plt.savefig(local_save_fig.joinpath(f'{pid}_ch_extremes.png'))
            plt.close(fig)
    except:
        skip_pids = np.concatenate((skip_pids, np.array([count+count_start])))

np.save(local_save_data.joinpath('skip_pids.npy'), skip_pids)
np.save(local_save_data.joinpath('list_pidoutlier.npy'), list_pidoutlier)
