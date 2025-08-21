##
from ephysatlas.outliers import generate_testset, outlier_score_svm
from pathlib import Path
from one.api import ONE
import ephysatlas.data
import ephysatlas.aggregation
from ephysatlas.features import voltage_features_set
from ephysatlas.features import EphysTransformer
from ephysatlas.plots import plot_histogram, select_series
import matplotlib.pyplot as plt
import numpy as np
##
one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
mapping = 'Beryl'
features = voltage_features_set()

base_os = Path('/Users/gaellechapuis')
# base_os = Path('/home/gaelle/')
base_path = base_os.joinpath('Documents/Work/EphysAtlas')

local_data_path = base_path.joinpath('Data/2025-08-V1')
# local_data_path = Path('/home/gaelle/Documents/Work/EphysAtlas/')
label_baseline = '2025_W28'
load_data_path__baseline = local_data_path.joinpath(label_baseline)

local_save_fig = base_path.joinpath('Fig/Simulation/EA_Denoised')

strict = True
load_denoised = False
if not load_denoised:
    strict = False


## ---- BASELINE DATA ----
REDOWNLOAD = False
if REDOWNLOAD or not load_data_path__baseline.exists():
    download_path = ephysatlas.data.download_tables(load_data_path__baseline.parent, label=label_baseline, one=one)

df_voltage = ephysatlas.data.read_features_from_disk(local_data_path.joinpath(label_baseline),
                                                     strict=strict,
                                                     load_denoised=load_denoised)

##
APPLY_DENOISING = False
APPLY_TRANSFORMER = True

if not load_denoised:
    if APPLY_DENOISING:  # This applies the transformer automatically
        # Apply denoising without bad channel interpolation
        df_voltage['channel_labels'] = 0
        df_voltage = ephysatlas.aggregation.denoise_raw_features_data(df_voltage)

    elif APPLY_TRANSFORMER:  # Applies transformer without denoising first
        df_voltage = EphysTransformer().fit_transform(df_voltage)

df_voltage = df_voltage.reset_index().dropna()

##
# -- Check that features are in df columns
setfeature = set(df_voltage.columns).intersection(set(features))
setfeature.discard("channel_labels")  # Remove channel labels to compute outliers
features = sorted(list(setfeature))
##
# Compute outlier score

regions = df_voltage[mapping + '_id'].unique()
regions = [997]
features = ['alpha_mean']

for feature in features:
    for region in regions:
        df_train = select_series(df_voltage, features=[feature] + ['pid'], acronym=None, id=region, mapping=mapping)
        n_pid_train = len(df_train['pid'].unique())

        X_train = np.log(df_train[feature].to_numpy())
        if len(X_train) > 10:
            X_test = generate_testset(X_train)

            score_svm = outlier_score_svm(X_train, X_test)

            fig, axs = plt.subplots(2, 1, sharex=True)
            plot_histogram(X_train, ax=axs[0], xlabel=f'Region ID: {region} - {feature}',
                               title=f'N PID train: {n_pid_train}, N Sample train: {len(X_train)}')
            axs[1].scatter(X_test, score_svm, c=score_svm, cmap='winter', s=100,
                        edgecolor='k', marker='o', zorder=1, vmin=0.0, vmax=1.0)

            # plt.savefig(local_save_fig.joinpath(f'TestTrain_{region}_{feature}.png'))
            # plt.close(fig)