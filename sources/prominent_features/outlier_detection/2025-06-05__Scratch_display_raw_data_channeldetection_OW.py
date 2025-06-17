##
import matplotlib.pyplot as plt
import pandas as pd
from ephys_atlas.data import load_voltage_features
import numpy as np
from pathlib import Path
from one.api import ONE
import ephys_atlas.data
from ephys_atlas.data import load_voltage_features
from ephys_atlas.features import voltage_features_set
from brainbox.io.one import SpikeSortingLoader
from ibldsp.voltage import detect_bad_channels
import scipy.signal
from brainbox.ephys_plots import plot_brain_regions
from ibllib.plots import Density
from ephys_atlas.plots import plot_probe_rect2, figure_features_chspace

one = ONE()
DOWNLOAD = False
mapping = 'Beryl'
features = voltage_features_set()
rawephys_plot_start_type = 't0'

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
local_save = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_04June2025_V2')
local_save_data = local_save.joinpath('data')
local_save_fig = local_save.joinpath('fig')
if not local_save_fig.exists(): local_save_fig.mkdir()

# LABEL :  2024_W04, 2023_W51_autism

## ---- BASELINE DATA ----
label = "2024_W04"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping)  # df_clusters, df_channels, df_probes

df_base = df_voltage

# ---- AUTISM DATA ----
label = "2023_W51_autism"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage_test, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping)  # df_clusters, df_channels, df_probes

#
# -- Check that features are in df columns
features = sorted(list(set(df_voltage.columns).intersection(set(features))))

## Plot for a given PID the outliers distributions

# Load data
pid_outliers = np.load(local_save_data.joinpath('list_pidoutlier.npy'))
pid = '4cb60c5c-d15b-4abd-8cfd-776bc5a81dbe'
# pid = pid_outliers[1]  # 17 is case where outlier detection from OW does not work

dictout = np.load(local_save_data.joinpath(f'{pid}_dictout.npy'), allow_pickle='TRUE').item()
df_new = pd.read_parquet(local_save_data.joinpath(f'{pid}_df_save.pqt'))
regions = np.unique(df_new[mapping + '_id']).astype(int)

# df_new['p_tot'] = 1.
# for feature in features:
#     df_new['p_tot'] = df_new[f'{feature}_q'] * df_new['p_tot']

df_new['p_tot'] = 0.
for feature in features:
    df_new['p_tot'] = df_new[f'{feature}_extremes'] + df_new['p_tot']

##
ssl = SpikeSortingLoader(pid=pid, one=one)
channels = ssl.load_channels()

# Get AP and LFP spikeglx.Reader objects
sr_ap = ssl.raw_electrophysiology(band="ap", stream=True)
t0 = 100  # timepoint in recording to stream
s_event = int(ssl.samples2times(t0, direction='reverse'))
# get the AP data surrounding samples
window_secs_ap = [-0.05, 0.05]  # we'll look at 50ms before and after the event for AP
first, last = (int(window_secs_ap[0] * sr_ap.fs) + s_event, int(window_secs_ap[1] * sr_ap.fs + s_event))
raw_ap = sr_ap[first:last, :-sr_ap.nsync].T

channel_labels, _ = detect_bad_channels(raw_ap, fs=sr_ap.fs, display=True)

# Display
sos_ap = scipy.signal.butter(3, 300 / sr_ap.fs / 2, btype='highpass', output='sos')  # 300 Hz high pass AP band
filtered_ap = scipy.signal.sosfiltfilt(sos_ap, raw_ap)
##
df_new = df_new.reset_index()
df_new = df_new.sort_values(by='channel')
##
# displays the AP band and LFP band around this stim_on event
fig, axs = plt.subplots(1, 4, gridspec_kw={'width_ratios': [0.1, 0.1, 0.85, .05]}, figsize=(15, 9))
Density(- filtered_ap, fs=sr_ap.fs, taxis=1, ax=axs[2])
plot_brain_regions(channels["atlas_id"], channel_depths=channels["axial_um"], ax=axs[3], display=True)
axs[0].plot(channel_labels, np.linspace(0, len(channel_labels), len(channel_labels)), 'b')
axs[0].set_ylim([0, len(channel_labels) + 1])
axs[0].title.set_text('channel labels')
axs[1].plot(df_new['p_tot'], np.linspace(0, len(channel_labels), len(channel_labels)), 'r')
axs[1].set_ylim([0, len(channel_labels) + 1])
axs[1].title.set_text('outliers')
axs[2].title.set_text(f'PID {pid}')

#Plot outliers
indx_outliers = np.where(df_new['p_tot']>0)[0]
axs[2].plot(np.ones(indx_outliers.shape)+10, indx_outliers, 'xr')

indx_outliers = np.where(channel_labels>0)[0]
axs[2].plot(np.ones(indx_outliers.shape)+5, indx_outliers, 'xb')

fig.savefig(local_save_fig.joinpath(f'{pid}_channel_noise_outlier.png'))

##
df_ch = pd.DataFrame(channels)
df_ch['channel_labels'] = channel_labels

df_new = df_new.merge(
    df_ch[['lateral_um', 'axial_um', 'channel_labels']],
    on=['lateral_um', 'axial_um'],
    how='left'  # Use 'left' to preserve all rows in df_new
)
##
xy = df_new[['lateral_um', 'axial_um']].to_numpy()
plot_feat = [s + '_extremes' for s in features]
plot_feat.append('p_tot')
plot_feat.append('channel_labels')
fig, axs = figure_features_chspace(df_new, plot_feat, xy, pid=pid, mapping=mapping,
                                   plot_rect=plot_probe_rect2)
