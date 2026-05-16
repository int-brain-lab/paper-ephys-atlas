---
description: Load the Allen Gene Expression Atlas (AGEA) volumes using iblatlas. Use when the user asks to load AGEA, gene expression volumes, or the gene expression atlas.
---

# Load AGEA (Allen Gene Expression Atlas)

When the user asks to load AGEA or gene expression volumes, use this pattern.

## Pattern

```python
from iblatlas.genomics import agea

df_genes, expression_volumes, atlas_agea = agea.load(label='processed')
```

## Outputs

| Variable | Description |
|---|---|
| `df_genes` | DataFrame with one row per gene; key column: `gene` (gene symbol string) |
| `expression_volumes` | Array of 3-D volumetric gene expression data, indexed by row position in `df_genes` |
| `atlas_agea` | `AllenAtlas`-like object with `.bc` coordinate converter and `.plot_cslice` / `.plot_sslice` methods |

## Key points

- `label='processed'` loads the denoised expression volumes (default omits denoising); omit the argument to load raw volumes.

- Select a gene volume by index: `igene = np.where(df_genes['gene'] == 'Slc17a7')[0][0]`, then `expression_volumes[igene]`.
- Coordinates via `atlas_agea.bc`: `.x2i()`, `.y2i()`, `.z2i()` convert MNI metres → voxel indices.
- Pass a gene volume directly to `atlas_agea.plot_cslice(y, volume=expression_volumes[igene], cmap='Blues')`.
