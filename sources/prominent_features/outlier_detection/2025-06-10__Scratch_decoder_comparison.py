##
import torch
from one.api import ONE
from ephysatlas.region_inference import infer_regions
from ephysatlas.decoding import load_model
from pathlib import Path
import pandas as pd
import numpy as np
from iblatlas.atlas import BrainRegions
from iblutil.numerical import ismember
from ephys_atlas.plots import plot_probe_rect2, get_color_br
import matplotlib.pyplot as plt

# import os
# os.environ["DYLD_LIBRARY_PATH"] = "/opt/anaconda3/envs/iblenv/lib/python3.10/site-packages/torch/lib"

local_data_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June')
model_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Decoder_June/model/2024_W50_Cosmos_voter-snap-pudding')
local_save = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas/Fig/OUTLIER_Autism_04June2025_V2')
local_save_data = local_save.joinpath('data')

mapping_outlier = 'Beryl'
mapping_model = 'Cosmos'

# Note: the model needs to be manually shared for now, ask OW or PR
one = ONE()

# pid = '4cb60c5c-d15b-4abd-8cfd-776bc5a81dbe' #RUN
# pid = "8ff14841-9cec-4e94-891a-e957f02df8b7" #BUG
pid = '9f4c7582-303e-4079-865b-4987698d9355'  #BUG
# pid = '3d67275d-aba0-43a2-9fad-3dc0d4c6797a'  #BUG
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

## load outliers
dictout = np.load(local_save_data.joinpath(f'{pid}_dictout.npy'), allow_pickle='TRUE').item()
df_new = pd.read_parquet(local_save_data.joinpath(f'{pid}_df_save.pqt'))
# regions_outliers = np.unique(df_new[mapping_outlier + '_id']).astype(int)
regions = BrainRegions()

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

# Take fold 1 TODO make a better average / smoothing
fold = 0
dict_model = load_model(model_path.joinpath(f'FOLD0{fold}'))
predict_indx = predicted_regions[fold,:].astype(int)

aids = np.array(dict_model["meta"]["CLASSES"])
_, rids = ismember(aids, regions.id)

predict_region_id = aids[predict_indx]
# predict_region_acronym = cosmos_acronym[predict_indx]
#
df[mapping_model + "_predict_id"] = predict_region_id
# df[mapping_model + "_predict_acronym"] = predict_region_acronym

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


## Plot
fig, axs = plt.subplots(1, 2, sharey=True)  # +2

xy = df_plot[['lateral_um', 'axial_um']].to_numpy()
# Plot brain region along probe depth with color code
color = get_color_br(df_plot, regions, mapping=mapping_model)
plot_probe_rect2(xy, color, ax=axs[0])  # + 1
axs[0].set_title(f'Original - {mapping_model}', rotation=90)

color = get_color_br(df_plot, regions, mapping=mapping_model + "_predict")
plot_probe_rect2(xy, color, ax=axs[1])  # + 1
axs[1].set_title(f'Predicted - {mapping_model}', rotation=90)

# Add pid as suptitle
# pid = pid_df.index[0][0]
fig.suptitle(f"PID {pid}", y=0.08)