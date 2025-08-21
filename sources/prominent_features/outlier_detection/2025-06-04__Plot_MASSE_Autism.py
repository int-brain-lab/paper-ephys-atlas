##
import tqdm
from ephys_atlas.plots import plot_histogram, plot_probe_rect2
from ephys_atlas.plots import select_series
import pandas as pd
from ephys_atlas.data import load_voltage_features
from ephys_atlas.plots import figure_features_chspace
import numpy as np
from pathlib import Path
from one.api import ONE
import ephys_atlas.data
from ephys_atlas.data import load_voltage_features
from ephys_atlas.features import voltage_features_set
from scipy import stats
from brainbox.io.one import SpikeSortingLoader
import matplotlib.pyplot as plt
import scipy.signal
from brainbox.ephys_plots import plot_brain_regions
from ibllib.plots import Density
from iblatlas.atlas import BrainRegions

br = BrainRegions()

one = ONE()
DOWNLOAD = True
mapping = 'Beryl'
features = voltage_features_set()
rawephys_plot_start_type = 't0'

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
local_save = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_18Aug2025')
local_save_data = local_save.joinpath('data')
local_save_fig = local_save.joinpath('fig2')
if not local_save_fig.exists(): local_save_fig.mkdir()

# LABEL :  2024_W04, 2023_W51_autism

## ---- BASELINE DATA ----
label = "2024_W50"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping)  # df_clusters, df_channels, df_probes

df_base = df_voltage

## ---- AUTISM DATA ----
label = "2023_W51_autism"
if DOWNLOAD:
    df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(
        label=label, local_path=local_data_path, one=one)
df_voltage_test, _, _, _ = \
    load_voltage_features(local_data_path.joinpath(label), mapping=mapping)  # df_clusters, df_channels, df_probes

##
# -- Check that features are in df columns
features = sorted(list(set(df_voltage.columns).intersection(set(features))))
features.remove('cor_ratio')
## Plot for a given PID the outliers distributions

# Load data
pid_outliers = np.load(local_save_data.joinpath('list_pidoutlier.npy'))

for pid in tqdm.tqdm(pid_outliers, total=len(pid_outliers)):

    dictout = np.load(local_save_data.joinpath(f'{pid}_dictout.npy'), allow_pickle='TRUE').item()
    df_new = pd.read_parquet(local_save_data.joinpath(f'{pid}_df_save.pqt'))
    regions = np.unique(df_new[mapping + '_id']).astype(int)

    ##

    for region in regions:
        features_outlier = dictout[region]
        for feature in features_outlier:  # This will be skipped if no features (empty list)
            # Load data for that regions
            df_train = select_series(df_base, features=[feature],
                                     acronym=None, id=region, mapping=mapping)

            n_pid_train = len(df_train.reset_index()['pid'].unique())

            # Get channel indices that are in region, keeping only feature values
            df_test = select_series(df_new, features=[feature],
                                    acronym=None, id=region, mapping=mapping)
            # acronym = df_new.loc[df_new[f'{mapping}_id'] == id, acronym]

            # For all channels at once, test if outside the distribution for the given features
            train_data = df_train.to_numpy()
            test_data = df_test.to_numpy()

            score_out = select_series(df_new, features=[f'{feature}_q'],
                                      acronym=None, id=region, mapping=mapping).to_numpy()

            extremes = select_series(df_new, features=[f'{feature}_extremes'],
                                     acronym=None, id=region, mapping=mapping).to_numpy()

            # score_out2, _, _ = kde_proba_distribution(train_data, test_data)
            # np.testing.assert_equal(score_out2, score_out)

            # Plot
            fig, ax = plt.subplots()
            plot_histogram(train_data, ax=ax, xlabel=f'Region ID: {region} {br.id2acronym(region)} - {feature}',
                           title=f'N PID train: {n_pid_train}',
                           normalise=True)
            sc = plt.scatter(test_data, np.ones(test_data.shape) - 1.01, c=score_out, cmap='viridis', s=100,
                             edgecolor='k', marker='v', zorder=1, vmin=0.9, vmax=1)
            plt.scatter(test_data, np.ones(test_data.shape) - 1.015, c=extremes, cmap='winter', s=100,
                        edgecolor='k', marker='o', zorder=1, vmin=0.0, vmax=1.0)
            cbar = plt.colorbar(sc)
            cbar.set_label('Probability of being an outlier', rotation=270, labelpad=15)

            plt.savefig(local_save_fig.joinpath(f'{pid}__distribution_reg{region}_{feature}.png'))
            plt.close(fig)
    ##
    # Plot overall displays
    xy = df_new[['lateral_um', 'axial_um']].to_numpy()
    fig, axs = figure_features_chspace(df_new, features, xy, pid=pid, mapping=mapping, plot_rect=plot_probe_rect2,
                                       cmap='Spectral')
    plt.savefig(local_save_fig.joinpath(f'{pid}__all_features.png'))
    plt.close(fig)

    fig, axs = figure_features_chspace(df_new, [s + '_extremes' for s in features], xy, pid=pid, mapping=mapping,
                                       plot_rect=plot_probe_rect2)
    plt.savefig(local_save_fig.joinpath(f'{pid}__outliers.png'))
    plt.close(fig)

    ## STAT

    '''
    Kolmogorov–Smirnov (KS) Test
    scipy.stats.ks_2samp(base, test)
    Assesses if two samples are from the same continuous distribution.
    Good for moderate-to-large sample sizes.

    Anderson-Darling Test
    scipy.stats.anderson_ksamp([base, test])
    Similar to KS but more sensitive to differences in the tails.

    Cramér–von Mises Test
    scipy.stats.cramervonmises_2samp(base, test) (SciPy ≥1.7)
    Another nonparametric option with good overall power.
    '''

    # stat_cr = stats.cramervonmises_2samp(train_data, test_data)
    # stat_ks = stats.ks_2samp(train_data, test_data)
    # stat_ak = stats.anderson_ksamp([train_data.ravel(), test_data.ravel()], method=stats.PermutationMethod())

    ## Load raw ephys data
    ssl = SpikeSortingLoader(pid=pid, one=one)
    # The channels information is contained in a dict table / dataframe
    channels = ssl.load_channels()

    # Get AP and LFP spikeglx.Reader objects
    sr_lf = ssl.raw_electrophysiology(band="lf", stream=True)
    sr_ap = ssl.raw_electrophysiology(band="ap", stream=True)

    if rawephys_plot_start_type == 'stimOn':
        stimOn_times = one.load_object(ssl.eid, 'trials', collection='alf')['stimOn_times']
        event_no = 100
        # timepoint in recording to stream, as per the experiment main clock
        t_event = stimOn_times[event_no]
        # corresponding sample in the AP data
        s_event = int(ssl.samples2times(stimOn_times[event_no], direction='reverse'))
    else:
        t0 = 100  # timepoint in recording to stream
        s_event = int(ssl.samples2times(t0, direction='reverse'))

    # get the AP data surrounding samples
    window_secs_ap = [-0.05, 0.05]  # we'll look at 50ms before and after the event for AP
    first, last = (int(window_secs_ap[0] * sr_ap.fs) + s_event, int(window_secs_ap[1] * sr_ap.fs + s_event))
    raw_ap = sr_ap[first:last, :-sr_ap.nsync].T

    # get the LF data surrounding samples
    window_secs_ap = [-0.750,
                      0.750]  # we'll look at 750ms before and after the event because LF varies more slowly in time
    sample_lf = s_event // 12  # NB: for neuropixel probes this is always 12 because AP is sampled at 12x the frequency of LF
    first, last = (int(window_secs_ap[0] * sr_lf.fs) + sample_lf, int(window_secs_ap[1] * sr_lf.fs + sample_lf))
    raw_lf = sr_lf[first:last, :-sr_lf.nsync].T

    # Display
    sos_ap = scipy.signal.butter(3, 300 / sr_ap.fs / 2, btype='highpass', output='sos')  # 300 Hz high pass AP band
    sos_lf = scipy.signal.butter(3, 2 / sr_lf.fs / 2, btype='highpass', output='sos')  # 2 Hz high pass LF band
    filtered_ap = scipy.signal.sosfiltfilt(sos_ap, raw_ap)
    filtered_lf = scipy.signal.sosfiltfilt(sos_lf, raw_lf)

    # displays the AP band and LFP band around this stim_on event
    fig, axs = plt.subplots(2, 2, gridspec_kw={'width_ratios': [.95, .05]}, figsize=(18, 12))
    Density(- filtered_ap, fs=sr_ap.fs, taxis=1, ax=axs[0, 0])
    plot_brain_regions(channels["atlas_id"], channel_depths=channels["axial_um"], ax=axs[0, 1], display=True)
    Density(- filtered_lf, fs=sr_lf.fs, taxis=1, ax=axs[1, 0])
    plot_brain_regions(channels["atlas_id"], channel_depths=channels["axial_um"], ax=axs[1, 1], display=True)

    plt.savefig(local_save_fig.joinpath(f'{pid}__raw_data.png'))
    plt.close(fig)
