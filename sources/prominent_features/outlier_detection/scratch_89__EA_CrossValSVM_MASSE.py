##
from pathlib import Path
from one.api import ONE
import ephysatlas.data
import ephysatlas.aggregation
from ephysatlas.features import voltage_features_set
from ephysatlas.features import EphysTransformer
from ephysatlas.outliers import save_score_kde, score_svm_1pid
import numpy as np

from iblatlas.atlas import BrainRegions
br = BrainRegions()
##
one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
mapping = 'Beryl'
features = voltage_features_set()

local_data_path = Path('/home/gaelle/Documents/Work/EphysAtlas/')
# local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/2025-08-V1')
label_baseline = '2025_W28'
load_data_path__baseline = local_data_path.joinpath(label_baseline)

local_save_fig = Path('home/gaelle/Documents/Work/EphysAtlas/Fig/Simulation/EA_Denoised')

local_save_data = Path('/home/gaelle/Documents/Work/EphysAtlas/Data/12-08-2025_EA_outlier')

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
APPLY_TRANSFORMER = False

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
df_pids = df_voltage.copy().reset_index()
pids = df_pids['pid'].unique()

list_pidoutlier = list()
skip_pids = list()

for count, pid in enumerate(pids):
    try:
        # Take PID into new DF and drop PID from df_voltage (baseline distribution)
        idx = df_voltage[df_voltage['pid'] == pid].index

        df_new = df_voltage.loc[idx].copy()
        df_base = df_voltage.drop(idx).copy()

        # Compute outlier score
        df_save, dictout, has_outlier = score_svm_1pid(df_base, df_new, features, mapping)
        save_score_kde(df_save, dictout, has_outlier, local_save_data, filenamebase=pid)

        if has_outlier:
            list_pidoutlier.append(pid)

    except:
        skip_pids.append(pid)

np.save(local_save_data.joinpath('skip_pids.npy'), skip_pids)
np.save(local_save_data.joinpath('list_pidoutlier.npy'), list_pidoutlier)
