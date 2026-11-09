"""Linear-time 3D ACGs of the C4 units with spikeinterface, using the IBL constants.

Run in an environment with spikeinterface (here the ibl-brain-wide-bench venv). Same call as
ephysatlas.cells.compute_3d_acgs: compute_acgs_3d(window 2000 ms, bin 1 ms, 10 firing-rate
quantiles, smoothing 250 ms); the log-time resampling is done in c4_03 with ephysatlas.iblnpyx.
"""
import sys
import time
from pathlib import Path

import numpy as np
from spikeinterface.core import NumpySorting
from spikeinterface.postprocessing import compute_acgs_3d

# This environment need not have the paper's packages: ephys_atlas.paths from the repository's sources.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "sources"))
from ephys_atlas.paths import RESULTS_DIR  # noqa: E402

OUT = RESULTS_DIR / "unit_science" / "c4"
FS = 30000.0
name = sys.argv[1] if len(sys.argv) > 1 else "c4_spike_trains.npz"
trains = np.load(OUT / name)
uids, acgs = [], []
t0 = time.time()
for i, key in enumerate(trains.files):
    st = trains[key]
    sorting = NumpySorting.from_samples_and_labels(samples_list=[np.round(st * FS).astype(np.int64)],
                                                   labels_list=[np.zeros(len(st), np.int64)], sampling_frequency=FS)
    a, _, _ = compute_acgs_3d(sorting, window_ms=2000.0, bin_ms=1.0, num_firing_rate_quantiles=10, smoothing_factor=250.0, n_jobs=1)
    uids.append(key.replace("__", ":")); acgs.append(a[0])
    if i % 10 == 0:
        print(f"{i + 1}/{len(trains.files)} {key} {len(st)} spikes, {time.time() - t0:.0f} s", flush=True)
np.savez(OUT / name.replace("spike_trains", "acg3d_linear"), uid=np.array(uids), acg3d_linear=np.stack(acgs))
print("done", np.stack(acgs).shape, f"{time.time() - t0:.0f} s")
