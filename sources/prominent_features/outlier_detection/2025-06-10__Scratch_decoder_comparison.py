##
import torch
from one.api import ONE
from ephysatlas.regionclassifier import infer_regions
from ephysatlas.regionclassifier import load_model
from pathlib import Path
import pandas as pd
import numpy as np
from ephys_atlas.plots import get_color_feat
from ephys_atlas.plots import plot_cumulative_probas
from iblatlas.atlas import BrainRegions
from iblutil.numerical import ismember
from ephys_atlas.data import load_voltage_features
from ephys_atlas.plots import plot_probe_rect2, get_color_br
import matplotlib.pyplot as plt
from ephysatlas.anatomy import ClassifierRegions, NEW_VOID

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June')
model_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June/model/2024_W50_Cosmos_voter-snap-pudding')
local_save = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_04June2025_V2')
local_save_data = local_save.joinpath('data')

mapping_outlier = 'Beryl'
mapping_model = 'Cosmos'

# Note: the model needs to be manually shared for now, ask OW or PR
one = ONE()
##

pid = '0b1a7cf3-b5a3-42ff-b0cc-9ca6a6fb4d20'

## Get the original label
# REGULAR PID
label = "latest" #"2024_W50"
local_df_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Data/23AprTest')
df_voltage, _, _, _ = \
    load_voltage_features(local_df_path.joinpath(label), mapping=mapping_model) # df_clusters, df_channels, df_probes
idx = df_voltage[df_voltage['pids'] == pid].index

if pid in df_voltage['pids']:
    df_new = df_voltage.loc[idx].copy()
    # df = df_new.copy()
    mapping_outlier = mapping_model
else:
    # AUTISM
    df_new = pd.read_parquet(local_save_data.joinpath(f'{pid}_df_save.pqt'))
    dictout = np.load(local_save_data.joinpath(f'{pid}_dictout.npy'), allow_pickle='TRUE').item()


## Compute features
features_path = local_data_path.joinpath(f'{pid}__features.pqt')
if not features_path.exists():
    # Placing import here to avoid warnings
    from ephysatlas.feature_computation import compute_features
    # Compute features
    df = compute_features(
        pid=pid,
        t_start=300.0,
        duration=1.0,
        one=one)
    # Save dataframe
    df.to_parquet(features_path)
else:
    # Load features
    df = pd.read_parquet(features_path)

## Run inferences
predicted_probas, predicted_regions = infer_regions(df, model_path)

## Remap original labels to prediction mapping

# regions = BrainRegions()
regions = ClassifierRegions()
regions.add_new_region(NEW_VOID)

# remap Beryl onto Cosmos as the model only runs on Cosmos
if mapping_outlier != mapping_model:
    df_new[mapping_model + "_id"] = regions.remap(
        df_new[mapping_outlier + "_id"], source_map=mapping_outlier, target_map=mapping_model
    )
    df_new[mapping_model + "_acronym"] = regions.id2acronym(
        df_new[mapping_model + "_id"]
    )
# Take the Cosmos unique indices as the output predicted_regions indexes into this
# cosmos_indices = np.unique(regions.mappings['Cosmos'])
# cosmos_acronym = regions.acronym[cosmos_indices]
n_fold = 5

for fold in range (0, n_fold):
    dict_model = load_model(model_path.joinpath(f'FOLD0{fold}'))
    predict_indx = predicted_regions[fold,:].astype(int)

    aids = np.array(dict_model["meta"]["CLASSES"])
    # _, rids = ismember(aids, regions.id)  # regions.acronym[rids]

    predict_region_id = aids[predict_indx]
    # predict_region_acronym = cosmos_acronym[predict_indx]
    #
    df[mapping_model + f"_predict{fold}_id"] = predict_region_id
    # df[mapping_model + "_predict_acronym"] = predict_region_acronym

##
# Average
predicted_probas_avg = np.mean(predicted_probas, axis=0)
idx = np.argmax(predicted_probas_avg, axis=1)

predict_region_id = aids[idx]
df[mapping_model + "_predictavg_id"] = predict_region_id

## Merge
# df_plot = df_new.merge(
#     df[['lateral_um', 'axial_um', mapping_model + "_predict_id"]],
#     on=['lateral_um', 'axial_um'],
#     how='left'  # Use 'left' to preserve all rows in df_new
# )

df_plot = df.merge(
    df_new[['lateral_um', 'axial_um', mapping_model + "_id"]],
    on=['lateral_um', 'axial_um'],
    how='left'  # Use 'left' to preserve all rows in df_new
)
# Nans can occur in the Cosmos_id column if channels are droped from original voltage dataframe, and present in feature
# re-compute
# Identify rows where column is NaN
nan_rows = df_plot[df_plot[mapping_model + '_id'].isna()]
# Get the indices of these rows
dropped_indices = nan_rows.index.tolist()
# Drop the rows
df_plot = df_plot.drop(index=dropped_indices)

# Drop these from all variables
predict_region_id = np.delete(predict_region_id, dropped_indices, axis=0)
predicted_probas = np.delete(predicted_probas, dropped_indices, axis=1)
predicted_probas_avg = np.delete(predicted_probas_avg, dropped_indices, axis=0)
predicted_regions = np.delete(predicted_regions, dropped_indices, axis=1)

## Plot
fig, axs = plt.subplots(1, 2+n_fold, sharey=True)  # +2

xy = df_plot[['lateral_um', 'axial_um']].to_numpy()
# Plot brain region along probe depth with color code
color = get_color_br(df_plot, regions, mapping=mapping_model)
plot_probe_rect2(xy, color, ax=axs[0])  # + 1
axs[0].set_title(f'Original - {mapping_model}', rotation=90)

color = get_color_br(df_plot, regions, mapping=mapping_model + "_predictavg")
plot_probe_rect2(xy, color, ax=axs[1])  # + 1
axs[1].set_title(f'AVG Predicted - {mapping_model}', rotation=90)

for fold in range(0, n_fold):
    color = get_color_br(df_plot, regions, mapping=mapping_model + f"_predict{fold}")
    plot_probe_rect2(xy, color, ax=axs[2+fold])  # + 1
    axs[2+fold].set_title(f'FOLD{fold} Predicted - {mapping_model}', rotation=90)

# Add pid as suptitle
# pid = pid_df.index[0][0]
fig.suptitle(f"PID {pid}", y=0.08)

## Plot cumul proba
def plot_cumproba(df1, predicted_probas, pid, aids, regions, n_folds=5):
    entropies = np.mean(-predicted_probas * np.log2(predicted_probas), axis=2).T

    fig, ax = plt.subplots(1, n_folds + 1, figsize=(16, 8), sharey=True)

    for i in range(0, n_folds):
        plot_cumulative_probas(predicted_probas[i], df1['axial_um'], aids=aids, regions=regions, ax=ax[i])
        ax[-1].plot(entropies[:, i], df1['axial_um'], label=f'Fold {i}', alpha=0.2)
        ax[i].set_title(f'Fold {i}')
    ax[-1].plot(entropies.mean(axis=1), df1['axial_um'], label='Mean', color='k')
    ax[-1].set_title('Entropies')
    fig.suptitle(f'PID {pid}')
    return fig
fig = plot_cumproba(df_plot, predicted_probas, pid, aids, regions, n_folds=5)
plt.show()
## For each channel, find avg proba over folds
aids_ch = df_plot[mapping_model + "_id"].to_numpy()

list_val = list()
for i_ch in range(0, len(aids_ch)):
    idx = np.where(aids == aids_ch[i_ch])[0][0]
    # Find column in predicted proba avg
    probval = predicted_probas_avg[i_ch, idx]

    list_val.append(probval)

df_plot['prob_values'] = np.array(list_val)

## Plot
fig, axs = plt.subplots(1, 3, sharey=True)  # +2

xy = df_plot[['lateral_um', 'axial_um']].to_numpy()
# Plot brain region along probe depth with color code
color = get_color_br(df_plot, regions, mapping=mapping_model)
plot_probe_rect2(xy, color, ax=axs[0])  # + 1
axs[0].set_title(f'Original - {mapping_model}', rotation=90)

color = get_color_br(df_plot, regions, mapping=mapping_model + "_predictavg")
plot_probe_rect2(xy, color, ax=axs[1])  # + 1
axs[1].set_title(f'AVG Predicted - {mapping_model}', rotation=90)

color = get_color_feat(df_plot['prob_values'], cmap_name='PuOr')
plot_probe_rect2(xy, color, ax=axs[2])
axs[2].set_title(f'Proba', rotation=90)

##
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.colors import Normalize
import numpy as np

fig, axs = plt.subplots(1, 3, sharey=True, figsize=(10, 4))

xy = df_plot[['lateral_um', 'axial_um']].to_numpy()

# Subplot 1
color = get_color_br(df_plot, regions, mapping=mapping_model)
plot_probe_rect2(xy, color, ax=axs[0])
axs[0].set_title(f'Original - {mapping_model}', rotation=90)

# Subplot 2
color = get_color_br(df_plot, regions, mapping=mapping_model + "_predictavg")
plot_probe_rect2(xy, color, ax=axs[1])
axs[1].set_title(f'AVG Predicted - {mapping_model}', rotation=90)

# Subplot 3 (with colorbar)
cmap = get_cmap('PuOr')
norm = Normalize(vmin=df_plot['prob_values'].min(), vmax=df_plot['prob_values'].max())

color = get_color_feat(df_plot['prob_values'], cmap_name='PuOr')
plot_probe_rect2(xy, color, ax=axs[2])
axs[2].set_title(f'Proba', rotation=90)

# Create dummy mappable for colorbar
sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])

# Shrink current figure space to make room for colorbar
fig.subplots_adjust(right=0.85)  # Shrink width of main plot area

# Add new axes for colorbar [left, bottom, width, height]
cbar_ax = fig.add_axes([0.88, 0.15, 0.02, 0.7])  # tweak these numbers if needed
cbar = fig.colorbar(sm, cax=cbar_ax)
cbar.set_label('Probability')

plt.show()
