"""Per-unit summaries of the 3D autocorrelogram and spike-triggered population coupling (stPC).

- acg_mean: [N, n_lags>0] rate-bin-averaged ACG at positive lags (the model input is log-scaled).
- burst_index: mean ACG at 3-10 ms over mean ACG at 200-300 ms (as Senzai et al. 2019, on the
  rate-averaged 3D ACG).
- refractory_ms: first positive lag at which the rate-averaged ACG reaches half its 0-50 ms maximum.
- stpc_peak: stPC value at lag 0 minus its mean at |lag| 60-80 ms (in the stPC units of the data).
"""
import numpy as np
from ephys_atlas.paths import DATA_DIR

from _common import DATA, UNIT_MODEL_REVISION

# The prepared unit data of the release (one directory per release, as in _release.unit_release).
P = DATA_DIR / "unit_level_model_data" / f"prepared_data_{UNIT_MODEL_REVISION}"
acg = np.load(P / "acgs.npy", mmap_mode="r")
st = np.load(P / "stpc.npy", mmap_mode="r")
t = np.load(P / "acgs_3d_times.npy")
ts = np.load(P / "stpc_times_ms.npy")
pos = t > 0
n = len(acg)
acg_mean = np.zeros((n, int(pos.sum())), np.float32)
for i in range(0, n, 4096):
    acg_mean[i:i + 4096] = np.asarray(acg[i:i + 4096], np.float32).mean(1)[:, pos]
tp = t[pos]
early = (tp >= 3) & (tp <= 10); late = (tp >= 200) & (tp <= 300)
burst_index = acg_mean[:, early].mean(1) / np.maximum(acg_mean[:, late].mean(1), 1e-6)
near = tp <= 50
mx = acg_mean[:, near].max(1, keepdims=True)
refr = np.array([tp[np.argmax(row >= 0.5 * m)] for row, m in zip(acg_mean[:, near], mx[:, 0])])
stv = np.asarray(st, np.float32)
stpc_peak = stv[:, np.argmin(np.abs(ts))] - stv[:, (np.abs(ts) >= 60)].mean(1)
np.savez(DATA / "unit_acg_stpc.npz", acg_mean=acg_mean, acg_times=tp, burst_index=burst_index, refractory_ms=refr,
         stpc_peak=stpc_peak, stpc_times=ts)
print("burst index percentiles", np.nanpercentile(burst_index, [5, 50, 95]), "refractory ms", np.percentile(refr, [5, 50, 95]),
      "stpc peak", np.percentile(stpc_peak, [5, 50, 95]))
