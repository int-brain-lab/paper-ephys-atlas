"""Load cell-level aggregate features for the IBL neuropixel brainwide project."""
from pathlib import Path
import pandas as pd
from one.api import ONE
import ephysatlas.data

PROJECT = 'ibl_neuropixel_brainwide_01'

root_path_projects = Path.home() / 'data' / 'ephys-atlas' / 'projects'
path_project = root_path_projects / PROJECT

if not (path_project / 'cell_aggregates' / 'good_clusters.pqt').exists():
    one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
    ephysatlas.data.download_cell_features(root_path_projects, project=PROJECT, one=one)

# Good units only (~108k units); stpc and stlfp rows align with df_clusters rows
df_clusters, stpc, stlfp = ephysatlas.data.read_cell_features(path_project)
# stpc:  (108672, 1000) spike template PCs
# stlfp: (108672,  250) LFP features

# All units including noise/MUA (~926k, no template arrays available)
df_all = pd.read_parquet(path_project / 'cell_aggregates' / 'all_clusters.pqt')
