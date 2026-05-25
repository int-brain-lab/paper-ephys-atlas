---
name: ea-load-encoding-volumes
description: Download and load the brainwide ephys atlas encoding volume (4-D volumetric representation of electrophysiological features at 25 µm CCF resolution). Use when the user asks to load encoding volumes, the ephys atlas volume, brainwide features as a volume, or brainwide_ephys_atlas_25um.
allowed-tools: [Read]
---
name: ea-load-encoding-volumes

# Load the Brainwide Ephys Atlas Encoding Volume

## Download and load

```python
from pathlib import Path
import numpy as np
from one.api import ONE
from ephysatlas.data import download_encoding_volume

one = ONE()
local_path = Path("/path/to/local/storage")

file_path = download_encoding_volume(local_path, label="2026_W12", one=one)
data = np.load(file_path, allow_pickle=True)
```

`allow_pickle=True` is required — `feature_names` is stored as an object array.

## Contents (N = number of features for the vintage)

| Key | Shape | Dtype | Description |
|---|---|---|---|
| `ephys_atlas_vol` | (456, 528, 320, N) | float16 | 4-D volume: x × y × z × features |
| `feature_names` | (N,) | object | Feature name strings |
| `mean_per_feature` | (N,) | float32 | Per-feature normalisation mean |
| `std_per_feature` | (N,) | float32 | Per-feature normalisation std deviation |
| `grid_shape` | (3,) | int32 | Volume grid dimensions [456, 528, 320] |
| `res_um` | (1,) | int32 | Voxel resolution in µm (25) |

For vintage `2026_W12` N = 41. Feature names include LFP band power (`rms_lf`, `psd_*`), AP band (`rms_ap`), and waveform shape features (`peak_val`, `trough_val`, slopes, etc.).

## Key points

- Select a feature volume by name: `vol = data['ephys_atlas_vol'][..., np.where(data['feature_names'] == 'rms_ap')[0][0]]`
- Values are **not** normalised — use `mean_per_feature` / `std_per_feature` to z-score if needed.
- List available vintages with `ephysatlas.data.list_available_labels(one=one, project="ea_active")`.
- S3 path: `aggregates/atlas/encoding_volumes/{project}/{label}/brainwide_ephys_atlas_25um.npz`