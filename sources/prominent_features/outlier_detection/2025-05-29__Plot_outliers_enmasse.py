from ephys_atlas.plots import plot_probe_rect2
import matplotlib.pyplot as plt
from ephys_atlas.data import load_voltage_features, download_tables
from ephys_atlas.features import voltage_features_set
from pathlib import Path
from ephys_atlas.plots import figure_features_chspace
from one.api import ONE
from ephys_atlas.outliers import kde_proba_1pid
import numpy as np

##
one = ONE()
mapping = 'Beryl'
label = 'latest'
features = voltage_features_set()
local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
local_save_fig = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_30May2025')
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
count_start = 0  #skip_pids[-1]+1
pids_skip = pids[count_start:]
# pids_skip = [pids[109]]

for count, pid in enumerate(pids_skip):
    try:
        print(f'{count+count_start} / {len(pids)-1}')
        # Take PID into new DF and drop PID from df_voltage (baseline distribution)
        idx = df_voltage[df_voltage['pids'] == pid].index

        df_new = df_voltage.loc[idx].copy()
        df_base = df_voltage.drop(idx).copy()

        # Compute outlier score
        df_save = kde_proba_1pid(df_base, df_new, features, mapping)

        if df_save['has_outliers'].sum() > 0:
            print(f'!!!! WARNING: PID {pid} is an outlier')
            # Plot
            pid_ch_df = df_save.copy()
            # Create numpy array of xy um (only 2D for plotting)
            xy = pid_ch_df[['lateral_um', 'axial_um']].to_numpy()
            # Plot
            fig, axs = figure_features_chspace(pid_ch_df, [s + '_extremes' for s in features], xy, pid=pid, mapping=mapping,
                                               plot_rect=plot_probe_rect2)
            plt.savefig(local_save_fig.joinpath(f'{pid}_ch_extremes.png'))
    except:
        skip_pids = np.concatenate((skip_pids, np.array([count+count_start])))

print(skip_pids)
np.save(local_save_fig.joinpath('skip_pids.npy'), skip_pids)