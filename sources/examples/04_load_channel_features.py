"""Load the ephys-atlas channel features dataframe."""
from pathlib import Path
from one.api import ONE
import ephysatlas.data
import ephysatlas.anatomy

PROJECT = 'ea_active'
VINTAGE = '2025_W28'  # replace or resolve automatically with get_latest_label()

root_path_features = Path.home() / 'data' / 'ephys-atlas' / 'features'
path_features = root_path_features / PROJECT / VINTAGE / 'agg_full'

if not path_features.exists():
    one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
    # list available vintages: ephysatlas.data.list_available_labels(one=one, project=PROJECT)
    ephysatlas.data.download_tables(root_path_features, label=VINTAGE, one=one)

# ClassifierAtlas downloads Allen brain templates on first use; reuse the object when possible
brain_atlas = ephysatlas.anatomy.ClassifierAtlas()

# strict=False skips schema validation (fine for exploration); load_denoised=False for raw features
df_features = ephysatlas.data.read_features_from_disk(path_features, brain_atlas=brain_atlas, strict=False)
