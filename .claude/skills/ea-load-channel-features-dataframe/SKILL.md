---
name: ea-load-channel-features-dataframe
description: Load the ephys-atlas channel features dataframe using the standard project pattern. Use when the user asks to load features, the features dataframe, channel features, or ephys-atlas recording data.
allowed-tools: [Read]
---
name: ea-load-channel-features-dataframe

# Load ephys-atlas features dataframe

Read `sources/examples/04_load_channel_features.py` for the canonical pattern and adapt it to context.

## If no VINTAGE is specified

Use `get_latest_label()` to resolve it automatically:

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
- `brain_atlas` is expensive to construct; reuse it across calls in the same session.
- Use `strict=True` when data integrity matters; `strict=False` for exploration.
- `load_denoised=False` loads raw (non-denoised) features.

## Probe details

Read `sources/examples/06_load_probe_details.py` for the canonical pattern.

`df_probes` has one row per insertion (1117 for `ibl_neuropixel_brainwide_01`):

| Column | Description |
|---|---|
| `pid` | Probe insertion UUID — join key to channel and cell features |
| `eid` | Session UUID |
| `probe_name` | Probe label within the session (e.g. `probe00`) |
| `probe_serial` | Hardware serial number |
| `neuropixel_version` | Probe hardware version |
| `lab` | Lab name |
| `pname` | Brain region target name |
| `spike_sorting` / `spike_sorting_version` | Spike sorter name and version |
| `histology` | Histology registration status |
| `record_length` | Recording duration (seconds) |
| `bwm` | Whether insertion is part of the Brain-Wide Map freeze |

Probe details live at `projects/{project}/df_probe_details.pqt` on S3 and are downloaded with `ephysatlas.data.download_probe_details()` — a lightweight call (~1 MB, separate from `download_tables()`). Use `download_cell_features()` for the ~1 GB cell aggregates, or `download_project_data()` for both at once. See [[ea-load-cell-features]] for the other tables in the same project folder.
