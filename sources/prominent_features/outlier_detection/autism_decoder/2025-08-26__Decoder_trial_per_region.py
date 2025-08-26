
##
from pathlib import Path

import pandas as pd

from ephysatlas.features import voltage_features_set
from ephysatlas.plots import select_series
from ephysatlas.anatomy import ClassifierRegions, NEW_VOID
br = ClassifierRegions()
br.add_new_region(NEW_VOID)
from ephysatlas import autism_decoding

mapping = 'Beryl'

base_path = Path('/Users/gaellechapuis/Documents/Work/EphysAtlas')
local_data_path = base_path.joinpath('Data/2025-08-V1')
local_save_fig = base_path.joinpath('Fig/Classifier')
if not local_save_fig.exists(): local_save_fig.mkdir()

# features = voltage_features_set(features_list = ["raw_lf_csd"])
features_original = voltage_features_set()

path_baseline = local_data_path.joinpath('2025_W28')
path_autism = local_data_path.joinpath(Path('autism/agg_full'))


df_autism, df_voltage, features = autism_decoding.get_autism_baseline_data(path_autism, path_baseline,
                                     APPLY_DENOISING = False, APPLY_TRANSFORMER = True,
                                     strict = True, load_denoised = False,
                                     features=features_original, br=None)


##
# region = 726
# df_region_autism = select_series(df_autism, features=['pid', 'channel'] + features, id=region, mapping=mapping)
# df_region_baseline = select_series(df_voltage, features=['pid', 'channel'] + features, id=region, mapping=mapping)
#
# pid_metrics, weighted_recall, feature_importances = autism_decoding.pid_cv_region_summary(
#     df_region_baseline, df_region_autism, features, model_type="log_reg")
#
#
# ## Plot
# from ephysatlas.plots import plot_histogram
# import matplotlib.pyplot as plt
# import seaborn as sns
#
# # feature = feature_importances['feature'].values[-1]
# feature = feature_importances['feature'].values[0]
#
# fig, axes = plt.subplots(3, 1, figsize=(12, 5), sharex=True)
# plot_histogram(df_region_baseline[feature].to_numpy(), axes[0], normalise=True,
#                title=f'Region {region} {br.id2acronym(region)}, Feature {[feature]}, weighted_recall {weighted_recall}')
# plot_histogram(df_region_autism[feature].to_numpy(), axes[2], normalise=True)
# sns.scatterplot(data=df_region_autism, x=feature, y="pid", hue="pid", legend=False, ax=axes[1])
# fig.tight_layout()

##
import pandas as pd
import tqdm

regions = df_autism[mapping + '_id'].unique()

df_regions = pd.DataFrame()

for count, region in tqdm.tqdm(enumerate(regions), total=len(regions)):
    df_region_autism = select_series(df_autism, features=['pid', 'channel'] + features, id=region, mapping=mapping)
    df_region_baseline = select_series(df_voltage, features=['pid', 'channel'] + features, id=region, mapping=mapping)

    pid_metrics, weighted_recall, feature_importances = autism_decoding.pid_cv_region_summary(
        df_region_baseline, df_region_autism, features, model_type="log_reg")

    feature_importances['region'] = region
    feature_importances['weight'] = weighted_recall

    df_regions = pd.concat([df_regions, feature_importances])

df_regions.to_parquet(local_save_fig.joinpath('df_regions.pqt'))