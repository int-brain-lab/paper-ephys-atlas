---
name: ea-load-merfish-dataframes
description: Load the MERFISH single-cell atlas using iblatlas. Use when the user asks to load MERFISH, single-cell atlas data, or cell-type data.
allowed-tools: [Read]
---
name: ea-load-merfish-dataframes

# Load MERFISH single-cell atlas

Read `sources/examples/05_load_merfish.py` for the canonical pattern and adapt it to context.

## Outputs

| Variable | Description |
|---|---|
| `df_cells` | One row per cell; columns `x`, `y`, `z` (MNI metres), `class`, `subclass`, `supertype`, `cluster` (integer keys) |
| `df_classes` | Cell-class metadata; key column: `class_rgba` (packed int, convert with `merfish.int2rgb()`) |
| `df_subclasses` | Subclass metadata |
| `df_supertypes` | Supertype metadata |
| `df_clusters` | Cluster metadata |
| `df_neurotransmitters` | Neurotransmitter metadata |

## Key points

- Cell coordinates are in **metres** (MNI space); multiply by `1e6` for µm when plotting.
- Get RGB colours for scatter plots: `rgb = merfish.int2rgb(df_classes.loc[df_cells['class'], 'class_rgba'])`.
- Filter a coronal slice: `mask = np.abs(df_cells['y'] - yslice) < (30 / 1e6)`.
- Use `df_cells['class']` as an index into `df_classes` (and similarly for other taxonomy levels).
