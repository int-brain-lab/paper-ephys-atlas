# Model training

Three entry points, one per published model family. Each trains **from scratch** and writes a
**publish-ready release directory** — the canonical artifact filenames at the root plus the
`ephysatlas_model.json` manifest as the single source of truth (no `meta.yaml`, no staging step).
That directory loads through `ephysatlas.load_pretrained` unchanged and is ready for
`scripts/publish_model_to_hf.py`.

| Family | Script | HF repo | `--method` label |
|---|---|---|---|
| Region classifier | `train_region_classifier.py` | `int-brain-lab/ea-decoder-channel-xgboost` | `xgboost` |
| Spatial encoder | `train_spatial_encoder.py` | `int-brain-lab/ea-encoder-channel` | `transformer` |
| Unit encoder | `train_unit_encoder.py` | `int-brain-lab/ea-encoder-unit` | `gmm` |

> Every command below takes `--help` for the **full, always-current** flag list. This README is a
> map — it shows the happy path and the flags you must pass, not an exhaustive parameter reference.

## Prerequisites

- **Install the repo** (editable): `pip install -e .` from the project root. This pulls in
  `ibleatools` (imported as `ephysatlas`), which the trainers load models and data through.
- **Authenticated ONE** for the feature tables. The trainers download each vintage's `ea_active`
  aggregate tables from IBL S3 via a `ONE()` client, so you need working Alyx credentials
  (`one.api.ONE` configured). The region and spatial trainers do this for you from `--vintage`.
- **`--vintage`** selects both the data and the release tag, e.g. `2026_W26`. It is the same string
  used as the Hugging Face revision at publish time, so a figure or downstream run can pin exactly
  the model+data pair it was trained on.
- **Run each family in its own process.** The region classifier imports `xgboost` at module scope
  and the encoders import `torch`; the two segfault together on macOS arm64. One trainer per
  `python …` invocation avoids it.

Commands are shown from the project root; adjust the paths to where you keep the feature cache.

## 1. Region classifier (XGBoost)

Downloads the vintage's features, fits N cross-validation folds (split on whole insertions) plus a
global model, and writes the folds, `split.json` and the manifest.

```bash
python sources/training/train_region_classifier.py \
    --vintage 2026_W26 \
    --data-dir ~/ea_active
```

Required: `--vintage`, `--data-dir` (where the feature tables are cached / downloaded). The model
directory is created under `<data-dir>/models` by default (override with `--models-dir`). Common
extras: `--n-folds`, `--feature-set`, `--device cpu|cuda`, `--seed`. See `--help`.

## 2. Spatial encoder (neighbour-inpainting transformer)

One command: downloads the vintage's tables, refits the context volumes, trains the encoder (and its
confidence model), builds the neighbour bank, and writes the release directory.

```bash
python sources/training/train_spatial_encoder.py \
    --vintage 2026_W26 \
    --data-dir ~/ea_active
```

Required: `--vintage`. Output defaults to `<data-dir>/<vintage>_encoder` (override with
`--model-dir`). Extras: `--epochs`, `--conf-epochs`, `--device cpu|cuda|mps` (auto-detected). See
`--help`.

## 3. Unit encoder (multimodal autoencoder + PT-GMM)

Two steps: first build the per-cell input arrays, then train from them.

```bash
# a. prepare the arrays (waveforms / acgs / ctx / xyz / pids) — lives in this repo (needs ONE/S3)
python -m ephys_atlas.unit_level_encoder.prepare_latest_cells_encoder_data \
    --out-dir ~/unit_arrays

# b. train from those arrays
python sources/training/train_unit_encoder.py \
    --data-dir ~/unit_arrays \
    --out-dir ~/models/2026_W26_unit \
    --vintage 2026_W26 \
    --split-json ~/ea_active/2026_W26_encoder/split.json
```

Training requires: `--data-dir` (the prepared arrays), `--out-dir`, `--vintage`. Pass `--split-json`
pointing at the **spatial encoder's** `split.json` so both models hold out the same probes — the
figures check this agreement before combining the two families. Extras: `--project`, `--device`.
See `--help` on both commands.

## Publishing a trained model

Each release directory is ready for `scripts/publish_model_to_hf.py`, which adds the model card, a
golden example and checksums. Packaging is offline and always safe to run; uploading is opt-in.

```bash
# package locally and self-test — no network, no token
python sources/scripts/publish_model_to_hf.py \
    --model-dir <model_dir> --features <agg_full dir>

# upload to a PRIVATE repo, tagging the vintage as the revision
HF_TOKEN=... python sources/scripts/publish_model_to_hf.py \
    --model-dir <model_dir> --features <agg_full dir> \
    --method <label> --repo-id int-brain-lab/<repo> --revision 2026_W26 --upload
```

Uploads always go to a **private** repo; make it public in the Hugging Face web UI once it has been
reviewed on the Hub. See `sources/scripts/publish_model_to_hf.py --help` for the full interface.
