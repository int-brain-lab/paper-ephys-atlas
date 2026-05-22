"""Load probe insertion metadata for the IBL neuropixel brainwide project."""
from pathlib import Path
from one.api import ONE
import ephysatlas.data

PROJECT = 'ibl_neuropixel_brainwide_01'

root_path_projects = Path.home() / 'data' / 'ephys-atlas' / 'projects'
path_project = root_path_projects / PROJECT

if not (path_project / 'df_probe_details.pqt').exists():
    one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
    ephysatlas.data.download_probe_details(root_path_projects, project=PROJECT, one=one)

# One row per insertion (1117 probes for ibl_neuropixel_brainwide_01)
df_probes = ephysatlas.data.read_probe_details(path_project)
