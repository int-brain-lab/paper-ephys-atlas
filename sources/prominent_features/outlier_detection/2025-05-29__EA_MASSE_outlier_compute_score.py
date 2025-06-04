from ephys_atlas.plots import plot_probe_rect2
import matplotlib.pyplot as plt
from ephys_atlas.data import load_voltage_features, download_tables
from ephys_atlas.features import voltage_features_set
from pathlib import Path
from ephys_atlas.plots import figure_features_chspace
from one.api import ONE
from ephys_atlas.outliers import kde_proba_1pid, save_score_kde
import numpy as np

##
one = ONE()
mapping = 'Beryl'
label = 'latest'
features = voltage_features_set()

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
local_save_fig = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_30May2025')
local_save_data = local_save_fig.joinpath('data')

if not local_data_path.exists(): local_data_path.mkdir()
if not local_save_fig.exists(): local_save_fig.mkdir()
if not local_save_data.exists(): local_save_data.mkdir()

# -- Force download and load Ephys atlas DF
# download_tables(local_data_path, label=label, one=one, verify=False, overwrite=False, extended=False)
df_voltage, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping) # df_clusters, df_channels, df_probes

# -- Check that features are in df columns
features = sorted(list(set(df_voltage.columns).intersection(set(features))))
# features = ['alpha_mean', 'rms_lf', 'depolarisation_slope']
##
df_pids = df_voltage.copy().reset_index()
pids = df_pids['pid'].unique()

skip_pids = np.array([])
count_start = 0
pids_skip = pids[count_start:]

list_pidoutlier = list()

for count, pid in enumerate(pids_skip):
    try:
        print(f'{count+count_start} / {len(pids)-1}')
        # Take PID into new DF and drop PID from df_voltage (baseline distribution)
        idx = df_voltage[df_voltage['pids'] == pid].index

        df_new = df_voltage.loc[idx].copy()
        df_base = df_voltage.drop(idx).copy()

        # Compute outlier score
        df_save, dictout, has_outlier = kde_proba_1pid(df_base, df_new, features, mapping)
        save_score_kde(df_save, dictout, has_outlier, local_save_data, filenamebase=pid)

        if has_outlier:
            list_pidoutlier.append(pid)

    except:
        skip_pids = np.concatenate((skip_pids, np.array([count+count_start])))

np.save(local_save_data.joinpath('skip_pids.npy'), skip_pids)
np.save(local_save_data.joinpath('list_pidoutlier.npy'), list_pidoutlier)
