---
license: cc-by-4.0
library_name: pytorch
tags:
  - neuroscience
  - electrophysiology
  - neuropixels
  - unit-level-encoder
  - international-brain-lab
---

# ELECTRA unit-level model {revision}

Predicts **which kinds of neurons you expect to record at a brain position**, and their expected
waveform phenotype. Trained by the
[International Brain Laboratory](https://www.internationalbrainlab.com/) on spike-sorted units of
the IBL data release `{data_vintage}` ({training_units} training units), for ELECTRA, the IBL
Electrophysiological Reference Atlas.

The model has four stages:

1. a multimodal autoencoder embeds each unit's multi-channel **waveform**, 3D
   **autocorrelogram** and **population coupling** ({modalities}) into a
   {latent_dim}-d latent -- its phenotype;
2. a **hierarchical Gaussian mixture** over the standardised latents: {n_types} putative cell
   types, each split into at most {max_subtypes} sub-types ({n_subtypes} in all). Assignment is
   top-down -- the most likely type, then the most likely of its sub-types -- so a unit's
   sub-type always lies inside its type. The types and sub-types are global;
3. the **sub-type weights depend on the molecular and cellular context** (PCA volumes of the
   molecular and cellular atlases) at the position: one network predicts the type weights, a
   second the shares of the sub-types within each type;
4. a **members readout** maps the model back to {n_features} interpretable waveform features:
   {features}. Each sub-type is represented by its training units, from anywhere in the brain,
   weighted by their posterior of the sub-type.

> **The input is a position.** `predict` takes `x, y, z` (IBL/Allen frame, metres) and returns the
> expected phenotype there: the local sub-type weights times each sub-type's expected features.
> `mixture_weights` returns the local putative cell-type composition itself.

## Quickstart

```python
import pandas as pd
from ephysatlas import load_pretrained

model = load_pretrained("{repo_id}", revision="{revision}")
df = pd.read_parquet("example/positions_sample.parquet")   # positions (x, y, z)
out = model.predict(df)                                     # one pred_<feature> column each
types = model.mixture_weights(df, level="type")             # putative cell-type composition
subtypes = model.mixture_weights(df)                        # ... and of the sub-types
draws = model.sample(df, n_samples=16)                      # training units drawn at each position
model.selftest()                                            # reproduces the shipped outputs
```

Units you recorded yourself can be embedded with `model.encode(waveform, acg, stpc)` (arrays shaped
as in `config.json`), then assigned to a putative cell type and sub-type with `model.assign(z)`.

## What ships here

- `autoencoder.pt`, `shared_latent_scaler.joblib` -- the phenotype encoder and its latent scaler.
- `types_gmm.joblib`, `subtypes_gmm.joblib`, `subtype_parent.npy` -- the types, the sub-types and
  the type of each sub-type.
- `context_transform.joblib`, `context_weights_types.pt`, `context_weights_subtypes.pt` -- context
  -> type and sub-type weights.
- `members.npz` -- the phenotype features of the training units and their sub-type posteriors
  (the readout; part of the model, like the stored points of any nearest-neighbour model).
- `agea_vol_pca.npy`, `merfish_vol_pca.npy` -- the molecular and cellular context volumes, the same frozen
  volumes as the channel-level model `{channel_model}` of release `{data_vintage}`.
- `split.json`, `config.json`, `preprocessing/unit_stats.npz`, `results/` -- the probe split, the
  training configuration, the training-data statistics and held-out evaluation summaries.

The recorded per-unit dataset (waveforms, ACGs, positions) is **not** here: it stays on IBL S3 and
is only needed to retrain the model or to reproduce the atlas-wide analyses.

> **First run downloads the Allen volume.** Sampling the context constructs an `AllenAtlas`, which
> fetches the Allen CCF volume (public, no account, a few hundred MB) once per machine.

## Reproducibility

**Pin the revision.** `revision="{revision}"` is an immutable tag; omitting it resolves to `main`,
which tracks the currently recommended model. `ephysatlas_model.json` records the training-time
environment and random seed; `model.selftest()` verifies your install reproduces the shipped
output (no IBL account needed).

## Citation

Please cite ELECTRA, the IBL Electrophysiological Reference Atlas. Model `{repo_id}`, version
`{revision}`, data release `{data_vintage}`.
