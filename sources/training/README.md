# Model training

One entry point per published model family. Each trains **from scratch** and writes a
**publish-ready release directory** -- the canonical artifact filenames at the root plus the
`ephysatlas_model.json` manifest as the single source of truth. That directory loads through
`ephysatlas.load_pretrained` unchanged.

| Family | Script | HF repo | `--method` label |
|---|---|---|---|
| Region classifier | `sources/training/train_region_classifier.py` | `int-brain-lab/ea-decoder-channel-xgboost` | `xgboost` |
| Channel-level interpolation model (spatial encoder) | `scripts/run_channel_model.py --mode train` | `int-brain-lab/ea-encoder-channel` | `transformer` |
| Unit-level interpolation model | `scripts/run_unit_model.py --mode train` | `int-brain-lab/ea-encoder-unit` | `hierarchical_gmm` |
| Channel transformer (ProbeTransformer) | `sources/training/train_probe_transformer.py` | `int-brain-lab/ea-decoder-channel-transformer` | — |

The two interpolation models are trained, packaged (model card, golden example + `selftest`,
checksums) and published (unless `--no-upload`) in one command by their `scripts/run_*_model.py`
driver; see the docstring at the top of each script. Their default mode, `inference`, loads the
published model from the Hub and runs a small example instead. Downloads go to `~/ephys-atlas/data`
and outputs to `~/ephys-atlas/results` (override with `--data-dir` / `--results-dir` or the
`EPHYS_ATLAS_DATA_DIR` / `EPHYS_ATLAS_RESULTS_DIR` environment variables). Train the channel model
of a vintage before its unit model: the unit model reuses the channel release's context volumes and
probe split.

> Every command below takes `--help` for the **full, always-current** flag list. This README is a
> map -- it shows the happy path and the flags you must pass, not an exhaustive parameter reference.

## Prerequisites

- **Install the repo** (editable): `pip install -e .` from the project root. This pulls in
  `ibleatools` (imported as `ephysatlas`), which the trainers load models and data through.
- **Authenticated ONE** for the feature tables. The trainers download each vintage's `ea_active`
  aggregate tables from IBL S3 via a `ONE()` client, so you need working Alyx credentials
  (`one.api.ONE` configured). The region and spatial trainers do this for you from `--vintage`.
- **`--vintage`** selects the data, the feature release (`YYYY_Www`, e.g. `2026_W42`), recorded as
  the manifest's `data_vintage`. **`--model-version`** (`X.Y.Z`, e.g. `0.0.1`) is the version of
  the model, recorded as `model_version` and used as the Hugging Face tag at publish time.
- **Run each family in its own process.** The region classifier imports `xgboost` at module scope
  and the encoders import `torch`; the two segfault together on macOS arm64. One trainer per
  `python …` invocation avoids it.

Commands are shown from the project root; adjust the paths to where you keep the feature cache.

## 1. Region classifier (XGBoost)

Downloads the vintage's features, fits N cross-validation folds (split on whole insertions) plus a
global model, and writes the folds, `split.json` and the manifest.

```bash
python sources/training/train_region_classifier.py \
    --vintage 2026_W42 --model-version 0.0.1 \
    --data-dir ~/ea_active
```

Required: `--vintage`, `--model-version`, `--data-dir` (where the feature tables are cached /
downloaded). The insertions the automatic QC marks bad (`ephysatlas.fixtures.pid_qc_filter`) are
left out. The model
directory is created under `<data-dir>/models` by default (override with `--models-dir`). Common
extras: `--n-folds`, `--feature-set`, `--device cpu|cuda`, `--seed`. See `--help`.

## 2. Interpolation models (channel and unit level)

```bash
python scripts/refresh_alignments.py  # once per vintage: channel and unit positions from the current Alyx alignments
python scripts/run_channel_model.py --mode train --vintage 2026_W42 --release-tag 0.0.1 [--no-upload]
python scripts/run_unit_model.py --mode train --channel-model-revision 0.0.1 --release-tag 0.0.1 [--no-upload]
```

The channel release `0.0.1` is trained on the 2026_W42 feature tables. The unit release `0.0.1`
reuses its probe split and context volumes (`--channel-model-revision`), so the two stay
consistent; its units are the cells aggregates of `ephysatlas.data.CELLS_AGGREGATES_LABEL`.

## 3. Unit-level region decoder (Point Transformer, figure 4)

Not a published family yet: no release directory and no `--help`. The scripts are `#%%` cell
scripts configured by environment variables (defaults live at the top of each file), so they can
also be stepped through interactively. Each probe's good units are one point cloud; the model
predicts a Cosmos region per unit from waveform, 3D ACG, stPC and the planned target location.

```bash
# a. train/val/test PIDs — reproduces the committed splits/2026_W37 byte for byte
python sources/training/make_train_val_test_split.py \
    --path_features ~/data/ephys-atlas/features/ea_active/2026_W37/agg_full \
    --out_dir <split dir>

# b. one training run (needs a GPU). Without PT_RUN_TRAINING=1 the script only builds the
#    data and model and runs its smoke checks.
PT_RUN_TRAINING=1 \
PT_SPLIT_DIR=sources/training/splits/2026_W37 \
PT_CELL_AGG_DIR=<...>/cells_aggregates \
PT_CHANNELS_PQT=<...>/2026_W37/agg_full/channels.pqt \
PT_SAVE_DIR=<output dir> \
python sources/training/train_point_transformer.py

# c. the figure-4 grid: {PT, MLP} x {+target, no target} x 5 seeds, ~30 min a run
PT_SWEEP_DIR=<sweep dir> python sources/training/run_class_mode_sweep.py

# d. the figure, from the sweep's test_predictions.npz files
PT_SWEEP_DIR=<sweep dir> PT_FIG_DIR=<figure dir> python scripts/figures/figure4.py --panels all
```

Run options for `train_point_transformer.py`: `PT_MODEL_VARIANT=pt|mlp` (the MLP baseline drops
the point-cloud U-Net), `PT_USE_TARGET_LOC=1|0`, `PT_SEED`, `PT_EPOCHS`, and
`PT_CLASS_MODE=mask_metric|all13|drop11`. The sweep sets these per run, launches each one with
`$PT_REPO/.venv/bin/python`, and passes the path variables through. The splits depend on
`ephysatlas.fixtures.misaligned_pids` and `spike_ephys.config.FEATURE_LIST`: if either changes,
step a gives different splits, so train on the committed ones.

## 4. Channel transformer (ProbeTransformer)

Predicts a Cosmos region per channel from the channel voltage features alone (no spike sorting).
A transformer reads a whole probe at once, with each channel's depth (`axial_um`) as position.
It trains one model per seed (5 by default) and packages them as one ensemble release.

Two steps. The train/val/test split is **not** drawn by the trainer: it reads the folder written
by `make_train_val_test_split.py`, so run that first, once per vintage. Commit the split
(`sources/training/splits/<vintage>`) so the run can be reproduced.

```bash
# a. the split (70/15/15 by probe, seed 42, misaligned and NaN-feature probes excluded)
python sources/training/make_train_val_test_split.py \
    --path_features ~/data/ephys-atlas/features/ea_active/2026_W39/agg_full \
    --out_dir sources/training/splits/2026_W39

# b. train the seeds and package the release (needs a GPU)
python sources/training/train_probe_transformer.py \
    --vintage 2026_W39 --model-version 0.0.1 \
    --data-dir ~/data/ephys-atlas/features
```

Required: `--vintage`, `--model-version`, `--data-dir` (features root; tables are read from, or downloaded to,
`<data-dir>/ea_active/<vintage>/agg_full`). `--split-dir` defaults to
`sources/training/splits/<vintage>`; the trainer stops with the command to run if it is missing.
Output goes to `--out-dir` (default `<data-dir>/models/<vintage>_probe_transformer`): one
`SEED0k/` per run (predictions, confusion matrix, training curves) and the release in
`ea-decoder-channel-transformer/`. Extras: `--seeds`, `--epochs` (for a quick smoke test),
`--project`. Hyperparameters are the `HPARAMS` block at the top of the script. See `--help`.

## Publishing a trained model

Each release directory is ready for `scripts/publish_model_to_hf.py`, which adds the model card, a
golden example and checksums. Packaging is offline and always safe to run; uploading is opt-in.

```bash
# package locally and self-test — no network, no token
python sources/scripts/publish_model_to_hf.py \
    --model-dir <model_dir> --features <agg_full dir>

# upload to a PRIVATE repo, tagged with the manifest's model_version
HF_TOKEN=... python sources/scripts/publish_model_to_hf.py \
    --model-dir <model_dir> --features <agg_full dir> \
    --method <label> --repo-id int-brain-lab/<repo> --upload
```

Uploads always go to a **private** repo; make it public in the Hugging Face web UI once it has been
reviewed on the Hub. See `sources/scripts/publish_model_to_hf.py --help` for the full interface.
