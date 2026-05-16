---
description: Load the ephys-atlas channel features dataframe using the standard project pattern. Use when the user asks to load features, the features dataframe, channel features, or ephys-atlas recording data.
---

# Load ephys-atlas features dataframe

When the user asks to load the features (or the features dataframe), write code following this pattern.

## Pattern

```python
from pathlib import Path
from one.api import ONE
import ephysatlas.data
import ephysatlas.anatomy

PROJECT = 'ea_active'
VINTAGE = '2025_W28'  # ask the user if not specified; or use get_latest_label() — see below

root_path_features = Path.home() / 'data' / 'ephys-atlas' / 'features'  # adjust to user's storage location
path_features = root_path_features / PROJECT / VINTAGE / 'agg_full'

if not path_features.exists():
    # ONE authentication required to access IBL datasets on AWS S3
    one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
    # list available vintages (optional, useful to pick one)
    # print(ephysatlas.data.list_available_labels(one=one, project=PROJECT))
    ephysatlas.data.download_tables(root_path_features, label=VINTAGE, one=one)
    # download is a few hundred MB

# ClassifierAtlas downloads Allen brain templates on first use (~slow); reuse the object when possible
brain_atlas = ephysatlas.anatomy.ClassifierAtlas()

# strict=False skips pandera schema validation (fine for exploratory work, use True for production)
# load_denoised=True (default) loads denoised features; False loads raw features
# mappings defaults to ['Cosmos', 'Beryl']
df_features = ephysatlas.data.read_features_from_disk(path_features, brain_atlas=brain_atlas, strict=False)
```

## If no VINTAGE is specified

If the user does not specify a vintage, use `get_latest_label()` to resolve it automatically:

```python
one = ONE(base_url='https://alyx.internationalbrainlab.org', mode='remote')
VINTAGE = ephysatlas.data.get_latest_label(one=one, project=PROJECT)
```

## Resulting dataframe

`df_features` has one row per recording channel (~383k channels for `2026_W12`, 63 columns):

| Column group | Examples |
|---|---|
| Spike waveform | `trough_val`, `peak_val`, `tip_val`, `recovery_slope`, `repolarisation_slope`, `polarity` |
| LFP / PSD bands | `psd_delta`, `psd_theta`, `psd_alpha`, `psd_beta`, `psd_gamma`, `psd_lfp`, `rms_lf`, `rms_ap` |
| CSD variants | `psd_delta_csd`, `psd_delta_csd_diff1`, `rms_lf_csd`, etc. |
| Aperiodic fit | `aperiodic_exponent`, `aperiodic_offset`, `decay_fit_r_squared` |
| Probe geometry | `axial_um`, `lateral_um` |
| MNI coordinates | `x`, `y`, `z` (recorded), `x_target`, `y_target`, `z_target` (planned) |
| Brain region | `acronym`, `atlas_id`, `Allen_id`, `Cosmos_id`, `Beryl_id`, `outside` |
| Misc | `spike_count`, `channel_labels`, `cor_ratio`, `alpha_mean`, `alpha_std` |

## Key points

- `PROJECT` is `'ea_active'` by default.
- `download_tables` stores files under `{root_path_features}/{PROJECT}/{VINTAGE}/agg_full/` — point `path_features` there.
- Download size is a few hundred MB (not GB).
- `brain_atlas` is expensive to construct; reuse it across calls in the same session.
- Use `strict=True` when data integrity matters; `strict=False` for exploration.
- `load_denoised=False` loads raw (non-denoised) features.