---
name: ea-load-cell-features
description: Load cell-level aggregate features (good units, spike templates, LFP features) for an IBL project. Use when the user asks for cell features, cluster features, spike templates, good units, stpc, stlfp, or single-unit data.
allowed-tools: [Read]
---
name: ea-load-cell-features


# Load cell-level aggregate features

Read `sources/examples/07_load_cell_features.py` for the canonical pattern and adapt it to context.

## Resulting data

`df_clusters` has one row per good unit (~108k units for `ibl_neuropixel_brainwide_01`):

| Column group | Examples |
|---|---|
| Identity | `pid`, `uuids`, `cluster_id` |
| Quality metrics | `label`, `firing_rate`, `amp_median`, `amp_max`, `contamination`, `slidingRP_viol`, `presence_ratio`, `noise_cutoff`, `drift` |
| Waveform | `amp_std_dB`, `bitwise_fail`, `ks2_label` |
| Location | `x`, `y`, `z` (MNI metres), `axial_um`, `lateral_um`, `acronym`, `atlas_id` |
| Coupling | `coupling_delay`, `coupling_strength` |

`stpc` — `(n_units, 1000)` spike template PCs, rows aligned with `df_clusters`.

`stlfp` — `(n_units, 250)` LFP features, rows aligned with `df_clusters`.

Both arrays are **memory-mapped** (`mmap_mode='r'`); index into them directly without loading the full ~1 GB.

## All units

```python
import pandas as pd
df_all = pd.read_parquet(path_project / 'cell_aggregates' / 'all_clusters.pqt')
```

`df_all` has ~926k rows (same 37 columns); includes noise and MUA. No template arrays available for this set.

## Key points

- `pid` is the join key to probe details (`df_probes`) and channel features (`df_features`).
- Data lives at `projects/{project}/cell_aggregates/` on S3; `download_project_data()` fetches the whole project folder (probe details + cell aggregates) in one call.
- See [[ea-load-channel-features-dataframe]] for channel-level features and probe details.
