---
license: cc-by-4.0
library_name: pytorch
tags:
  - neuroscience
  - electrophysiology
  - neuropixels
  - spatial-encoding
  - international-brain-lab
---

# ELECTRA channel-level model {revision}

Predicts the **electrophysiological feature vector expected at a channel's position** -- from
the anatomical context at that position and the recorded features of nearby channels on other
insertions (the position selects both; the network itself is not given coordinates). Trained by the
[International Brain Laboratory](https://www.internationalbrainlab.com/) on the feature release
`{data_vintage}` of ELECTRA, the IBL Electrophysiological Reference Atlas.

> **The input is a position, not features.** This is the inverse of the region classifier: that
> model takes features and returns a region; this one takes a channel's `x, y, z` (Allen frame,
> metres) and returns the {n_features} ephys features it would expect there. Feeding it the
> feature columns instead of coordinates is the most common mistake -- `predict` raises and names
> the coordinates it needs.

## What ships in this repo, and why all of it is needed

A published encoder is not the weights alone. `predict` cannot run without every one of:

- `{weights}` -- the trained network.
- the context PCA volumes (`agea_vol_pca.npy`, `merfish_vol_pca.npy`) -- the anatomical context
  it samples at each position: principal components of the molecular atlas (AGEA gene
  expression) and of the cellular atlas (MERFISH subclass cell-type densities, denoised with
  `iblatlas.genomics.merfish.denoise_volume`
  -- NaNs filled, Gaussian-smoothed, renormalised within the brain; see `config.context.sources`
  in `ephysatlas_model.json`).
- `neighbor_bank.npz` -- the **neighbour bank**: the position, standardised feature vector and
  insertion id of every training channel. At inference the model gathers the nearest recorded
  channels from this bank and attends to them, so the bank *is* part of the model, the way the
  stored points are part of a k-nearest-neighbours model. It cannot be reconstructed from the
  weights, which is why it is shipped here rather than recomputed on your machine.

Also published, for users who preprocess new recordings or evaluate the model:

- `preprocessing/channel_stats.npz` -- the training-data statistics: per-feature clipping
  thresholds (0.5th/99.5th percentiles of the training channels) and the feature and context
  standardisation.
- `split.json` -- the probe split (train / validation / test insertions).
- `results/` -- held-out evaluation summaries (per-feature test R²; confidence-model validation).
- `confidence_model.pt` -- a per-channel alignment-confidence model scoring how consistent a
  probe's recorded features are with this encoder's predictions at its reported positions; load it
  with `model.load_confidence_model()`.

> **First run downloads the Allen volume.** Building the context sampler constructs an
> `AllenAtlas`, which fetches the Allen CCF volume from `download.alleninstitute.org` (public, no
> account, a few hundred MB) the first time it runs on a machine, then caches it.

## Quickstart

```python
import pandas as pd
from ephysatlas import load_pretrained

model = load_pretrained("{repo_id}", revision="{revision}")
df = pd.read_parquet("example/features_sample.parquet")   # channel positions (x, y, z)
out = model.predict(df)                                    # one pred_<feature> column each
print(out.head())
```

`load_pretrained` is the entry point for every ephysatlas model, whatever its family -- it reads
`ephysatlas_model.json` and returns the right wrapper. Use it rather than importing a concrete
class, so your code keeps working as the package evolves.

`predict` returns one row per input channel, indexed identically to the input, with a
`pred_<feature>` column per entry in `outputs.columns`. The `pred_` prefix keeps `df.join(out)`
from colliding with the ground-truth feature columns of the same names.

## Inputs

- Indexed by `(pid, channel)`, one row per recording channel.
- The coordinate columns `x, y, z` named in `ephysatlas_model.json` under `inputs.columns`, in
  the Allen atlas frame, **in metres**. The feature columns are *not* read -- they are the output.

## Neighbourhood selection

For each query position the model attends to recorded channels within **{radius_um} µm**, taking
the **nearest {m_max}** (`selection: nearest`). This is deterministic: two calls on the same
input return identical predictions.

> Training used a *random* subset of the in-radius neighbours; this published `predict` takes the
> nearest instead. The two agree exactly whenever a position has at most {m_max} neighbours in
> radius, and differ only in dense regions where the training-time subset would itself have varied
> run to run. Deterministic output is the right contract for a published model.

## Limitations

- Trained on IBL Neuropixels 1.0 recordings in mouse. Transfer to NP2, other species or other
  rigs is untested.
- Coverage follows IBL brain-wide-map targeting; predictions far from any recorded channel fall
  back on anatomical context alone and are correspondingly weaker.

## Reproducibility

**Pin the revision.** `revision="{revision}"` is an immutable tag. Omitting `revision` resolves to
`main`, which tracks whichever model is currently recommended and *will* change when a new model
is published -- fine for a first look, not for anything you publish or re-run.

`ephysatlas_model.json` records the training-time `environment` and `random_seed`. Verify your
install reproduces the shipped output:

```python
model.selftest()
```

## Citation

Please cite ELECTRA, the IBL Electrophysiological Reference Atlas. Model `{repo_id}`, version
`{revision}`, feature release `{data_vintage}`.
