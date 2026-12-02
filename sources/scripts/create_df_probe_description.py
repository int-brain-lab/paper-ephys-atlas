# %%
import tqdm
from pathlib import Path
import ephysatlas.data
import numpy as np
import pandas as pd

import spikeglx
from brainbox.io.one import SpikeSortingLoader
from one.api import ONE

project = 'u19_proj1_multiareacom'
project = 'ibl_neuropixel_brainwide_01'
file_probe_details = Path(f'/datadisk/Data/paper-ephys-atlas/df_probe_details_{project}.pqt')
one = ONE(base_url='https://alyx.internationalbrainlab.org')
OVERWRITE = False
# import brainwidemap.bwm_loading
# df_bwm = brainwidemap.bwm_loading.bwm_query(one=one, freeze='2023_12_bwm_release')
df_bwm = pd.read_parquet('/datadisk/Data/paper-ephys-atlas/df_bwm.pqt')

def get_info(pid, insertion=None):
    if insertion is None:
        one.alyx.rest('insertions', 'read', id=pid)
    ssl = SpikeSortingLoader(one=one, pid=pid)
    ssl._get_spike_sorting_collection()
    info = dict(
        pid=pid,
        probe_serial=insertion['serial'],
        probe_name=insertion['name'],
        eid=insertion['session'],
        lab=insertion['session_info']['lab'],
        subject=insertion['session_info']['subject'],
        pname=insertion['name'],
        spike_sorting=ssl._get_spike_sorting_collection(),
        spike_sorting_version=ssl.get_version(),
        histology=ssl.histology,
        record_length=np.nan,
        channel_count=np.nan,
        neuropixel_version=None,
        probe_model=None,
        referencing_scheme=None,
    )
    try:
        sr = ssl.raw_electrophysiology(band='ap', stream=True)
        info['record_length'] = sr.rl
        info['channel_count'] = sr.nc - 1
        info['neuropixel_version'] = sr.version
        info['probe_model'] = spikeglx.get_probe_model(sr.meta)
        info['referencing_scheme'] = spikeglx.get_referencing_scheme(sr.meta)
        ssl.load_channels()
        info['histology'] = ssl.histology
    except Exception as e:
        import traceback
        print(traceback.print_exception(e))
        print(pid)
    return info


if not file_probe_details.exists() or OVERWRITE:
    pids, rest_pids = ephysatlas.data.atlas_pids(one, tracing=True, project_name=project)
    df_probe_details = {}
    for i, pid in tqdm.tqdm(enumerate(pids), total=len(pids)):
        if pid in df_probe_details:
            continue
        df_probe_details[pid] = get_info(pid, rest_pids[i])
    df_probes = pd.DataFrame(df_probe_details.values())

    df_probes['bwm'] = df_probes['pid'].isin(df_bwm['pid'])
    df_probes.to_parquet(file_probe_details)
else:
    df_probes = pd.read_parquet(file_probe_details)
