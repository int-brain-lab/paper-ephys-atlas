##
import torch
from one.api import ONE
import pandas as pd
from pathlib import Path
from ephysatlas.feature_computation import compute_features
from ephysatlas.regionclassifier import infer_regions
from ephysatlas.regionclassifier import load_model
import numpy as np
import scipy
from matplotlib import pyplot as plt
from ephys_atlas.plots import plot_cumulative_probas
from brainbox.io.one import SpikeSortingLoader
from ephysatlas.anatomy import ClassifierRegions, NEW_VOID
# from iblatlas.atlas import BrainRegions

model_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June/model/2024_W50_Cosmos_voter-snap-pudding')
# model_path = Path('/Users/gaellechapuis/Desktop/Reports/EphysAtlas/atlas-features/models/2024_W50_Cosmos_lid-basket-sense')
local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June')
local_save_fig = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_04June2025_V2/fig')

one = ONE()

# DO NOT USE: regions = BrainRegions()
regions = ClassifierRegions()
regions.add_new_region(NEW_VOID)
REDO = False
pid = '3d67275d-aba0-43a2-9fad-3dc0d4c6797a'

## Channels
ssl = SpikeSortingLoader(pid=pid, one=one)
sr_ap = ssl.raw_electrophysiology(band='ap', stream=True)

## Compute features
t0 = 300
duration = 1
features_path = local_data_path.joinpath(f'{pid}__{t0}__{duration}__features.pqt')
if not features_path.exists() or REDO:

    df = compute_features(
            pid=pid,
            t_start=t0,
            duration=duration,
            one=one)

    # Save dataframe
    df.to_parquet(features_path)
else:
    # Load features
    df = pd.read_parquet(features_path)

## Run inferences
predicted_probas, predicted_regions = infer_regions(df, model_path)

## Plot entropy
# Copied from https://github.com/int-brain-lab/ibldevtools/blob/f540aca3dd4845400f20a5e2bfa18637875a2c44/olivier/task-forces/2025-02-17_EA_features_extractor.py#L151
def plot_results(df, predicted_probas, dict_model, pid):
    features = dict_model['meta']['FEATURES'][:-4]
    aids = np.array(dict_model['meta']['CLASSES'])
    n_folds, n_channels, n_classes = predicted_probas.shape
    if predicted_probas.ndim == 2:
        predicted_probas = predicted_probas[np.newaxis, ...]

    df_depths = df.groupby('axial_um').mean()
    entropies = np.mean(-predicted_probas * np.log2(predicted_probas), axis=2).T

    fig, ax = plt.subplots(1, 1 + n_folds + 1, figsize=(16, 8), gridspec_kw={'width_ratios': [1] + [0.4] * n_folds + [0.2]}, sharey=True)

    ax[0].imshow(
        scipy.stats.zscore(df_depths.loc[:, features].to_numpy().astype(float)),
        extent=[0, len(features) + 1, df['axial_um'].min(), df['axial_um'].max()],
        vmin=-2,
        vmax=2,
        cmap="Spectral",
        aspect='auto', origin='lower'
    )
    ax[0].set_xticks(np.arange(len(features)) + 0.5)
    ax[0].set_xticklabels(features, rotation=90)
    for i in range(n_folds):
        plot_cumulative_probas(predicted_probas[i], sr_ap.geometry['y'][df.index], aids=aids, regions=regions, ax=ax[i + 1])
        ax[-1].plot(entropies[:, i], df['axial_um'], label=f'Fold {i}', alpha=0.2)
        ax[i + 1].set_title('Fold {i}')
    ax[-1].plot(entropies.mean(axis=1), df['axial_um'], label='Mean', color='k')
    # ax[-1].legend()
    ax[-1].set_title('Entropies')
    fig.suptitle(f'PID {pid}')
    return fig

fold = 0
dict_model = load_model(model_path.joinpath(f'FOLD0{fold}'))

fig = plot_results(df, predicted_probas, dict_model, pid)
plt.show()
fig.savefig(local_save_fig.joinpath(f'{pid}_decoder.png'))

