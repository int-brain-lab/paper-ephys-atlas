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

# Ephys Atlas unit-level encoder ({vintage})

A **per-unit** (per spike-sorted neuron) model, in two stages: a multimodal autoencoder embeds a
unit's multi-channel **waveform** and its **autocorrelogram** into a {latent_dim}-d latent -- its
phenotype -- and a Point-Transformer Gaussian mixture over those latents whose components read as
**putative cell types**. Trained by the
[International Brain Laboratory](https://www.internationalbrainlab.com/) on release `{vintage}`.

> **This model encodes; it does not `predict(df)`.** Its input is a unit's waveform + ACG arrays
> and its output is a point in a learned latent space, not a table of named predictions. So the
> interface is `encode` (and `reconstruct` / `components` / `assign`), not the `predict(df)` the
> region classifier and spatial encoder expose.

> **Requires an IBL/ONE account for atlas-wide use.** Unlike the other families, the recorded unit
> dataset is **not** shipped here -- it is pulled from IBL S3 via ONE at first use and cached
> locally. Encoding your *own* units needs only the weights below; reproducing the atlas-wide
> latents (`.latents()`) triggers the S3 fetch.

## Quickstart

```python
import numpy as np
from ephysatlas import load_pretrained

model = load_pretrained("{repo_id}", revision="{revision}")
z = model.encode(waveform, acg)          # [n_units, {latent_dim}] latent phenotype
rec = model.reconstruct(waveform, acg)   # waveform + ACG reconstruction
means, log_var = model.components()      # GMM putative cell types
```

`load_pretrained` is the entry point for every ephysatlas model -- it reads
`ephysatlas_model.json` and returns the right wrapper.

## What ships here

- `{ae}` -- the multimodal autoencoder.
- `{gmm}` -- the Point-Transformer GMM.
- the latent `StandardScaler`, and the unconditional GMM baseline.

The recorded per-unit dataset (waveforms, ACGs, positions) is **not** here: it is fetched from S3
via ONE, keeping this repository weights-only.

## Reproducibility

**Pin the revision.** `revision="{revision}"` is an immutable tag. Verify your install reproduces
the shipped output with `model.selftest()` (encode-only -- no S3, no account).

## Citation

Please cite the International Brain Laboratory Ephys Atlas. Model id `{model_id}`, vintage
`{vintage}`.
