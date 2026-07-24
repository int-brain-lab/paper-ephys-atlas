# Ephys Atlas — Pre-Release Review Plan

Each section lists what needs to be reviewed/polished/made available, and the code modules
identified so far. Fill in exact file paths as work progresses.

---

## 0. Shared infrastructure

| Item | Status | Notes |
|------|--------|-------|
| `paper-ephys-atlas` package installable (`uv`/`pip`) | | `paper-ephys-atlas/pyproject.toml` |
| Public-facing examples runnable end-to-end | | `sources/examples/` |
| Test suite passes (`pytest`) | | `sources/tests/` |
| Linting clean (`ruff`) | | |
| CLAUDE.md / README up to date | | `paper-ephys-atlas/README.md` |

---

## 1. Datasets

- 
### 1.1 IBL Neuropixels recordings
- Write Selection criteria and QC logic (Methods §Datasets — currently a TODO in the paper)
- Session list / metadata published on Alyx / ONE
- **Code**: `sources/ephys_atlas/data.py`, `sources/ephys_atlas/workflow.py`

### 1.2 Allen Gene Expression Atlas (AGEA)
Scraping from Allen API → 4 345-gene, 200 µm 3-D array
- Pre-processing pipeline: PPCA imputation → hemisphere merging → curtaining correction
- Stored as a 4-D float array in `iblatlas`
- **Code**: `sources/examples/02_download_gene_expression_atlas.py`
- **Repo**: `iblatlas` (`https://github.com/int-brain-lab/iblatlas`)

- Gene expression volumes loaded via agea.load(label='processed') from iblatlas — shape [~4000 genes, X, Z, Y]. Also returns a df_genes dataframe (one row per gene), but that's metadata, not the processing input.

  Preprocessing Pipeline (5 steps)

  1. Optional Gaussian blur — 3D, kernel=15, σ=3, applied per gene channel
  2. Reshape — flatten to [n_voxels, n_genes] for PCA
  3. Standardize — StandardScaler across genes per voxel
  4. PCA — reduce ~4000 genes → 275 components
  5. Reshape back to [275, X, Z, Y] volume



### 1.3 MERFISH cell-type density volumes
- Allen Brain Cell Atlas (~8.9 M cells, CCF-registered)
- Slice-wise aggregation → bilateral interpolation → float16 memory-mapped volumes
- Levels: class (34), subclass (338), supertype (1 201), cluster (5 322)
- **Code**: `sources/examples/05_load_merfish.py`
- **Repo**: `iblatlas`
MERFISH volumes (merfish_{level}.npy) from ~/.cache/iblatlas/merfish/ — these are 4D arrays (n_types, x, y, z) at 25 µm resolution, representing cell-type density per voxel. They're created upstream in iblatlas, not in this repo.

Preprocessing (4 steps, repeated in several files)

1. Drop non-neuronal classes — removes last 5 types (Astro-Epen, OPC-Oligo, OEC, Vascular, Immune), reducing ~34 → ~29 types
2. Fill NaNs — replace with 0, fill all-NaN voxels with Dirichlet noise
3. Gaussian smooth per channel (σ=0.5–3.0, optional)
4. Normalize per-voxel so probabilities sum to 1

---

## 2. Feature Extraction Pipeline

### 2.1 Channel-level features (AP + LFP + spike waveform)
Full table in `methods_channel_features.tex` — 29 features across 3 groups.

#### 2.1.1 Pre-processing
- LFP: bandpass 2–200 Hz, phase-shift correction, bad-channel interpolation, CAR
- AP: HP 300 Hz Butterworth-3, phase-shift correction, bad-channel interpolation, CAR, saturation muting
- **Repo**: `ibl-neuropixel` (white paper cited)
- **Data loading**: `ibleatools/src/ephysatlas/data.py`
- **Tests**: `ibleatools/tests/test_data.py`

#### 2.1.2 LFP features
`rms_lf`, `psd_lfp/delta/theta/alpha/beta/gamma`, `psd_residual_{band}`,
`aperiodic_offset/exponent`, `decay_fit_error/r_squared/n_peaks`
(computed with `specparam`)
- **Code**: `ibleatools/src/ephysatlas/feature_computation.py`
- **Code**: `ibleatools/src/ephysatlas/features.py`

#### 2.1.3 AP features
`rms_ap`, `cor_ratio`, `channel_labels`
- **Code**: `ibleatools/src/ephysatlas/feature_computation.py`
- **Code**: `ibleatools/src/ephysatlas/features.py`

#### 2.1.4 Spike waveform features (pre-sort, DARTsort)
`spike_count`, `alpha_mean/std`, `polarity`,
`peak_val/time`, `trough_val/time`, `tip_val/time`, `recovery_time`,
`depolarisation/repolarisation/recovery_slope`, spatial spread, spike velocity
- **Code**: `ibleatools/src/ephysatlas/feature_computation.py`
- **Code**: `ibleatools/src/ephysatlas/features.py`
- **Dep**: `dartsort` (cited)

#### 2.1.5 MAP/REDUCE pipeline
Large-scale distributed feature computation + aggregation tables
- **Code**: `ibleatools/src/ephysatlas/aggregation.py`
- **Code**: `ibleatools/src/ephysatlas/sdsc/computation_template.py`
- **Code**: `ibleatools/src/ephysatlas/sdsc/sdsc_utils.py`
- **Examples**: `ibleatools/examples/features_compute_raw_channel_features_IBL.py`
- **Examples**: `ibleatools/examples/features_compute_raw_channel_features_NP1.py`
- **Tests**: `ibleatools/tests/test_aggregation.py`, `test_aggregation_outputs.py`, `test_aggregation_zip.py`
- **Tests**: `ibleatools/tests/test_feature_computation.py`, `test_features.py`

### 2.2 Cluster/neuron-level features (post-sort)
Average spike waveforms, 3-D auto-correlograms (3D-ACG), firing statistics,
spike-triggered population coupling (stPC / stPR ±80 ms, LP 20 Hz)
- **Methods**: `includes/methods_cluster_features.tex`
- **Code**: `ibleatools/src/ephysatlas/cells.py`
- **Tests**: `ibleatools/tests/test_cells.py`
- **Load example**: `ibleatools/examples/data_load_units_features.py`

---

## 3. Encoding Models

### 3.1 Neighbor inpainting encoding model (channel-level)
Architecture: `NeighborEncoder` + `QueryEncoder` + `CrossBlock` attention → `EphysPredictor`.
Trained with `train_hybrid` (inpainting + optional InfoNCE contrastive loss).

2 models here, one predicting Channel features, the other one predicting Cluster features.

#### Inputs

| Tensor | Shape | Description |
|--------|-------|-------------|
| `ctx_q` | (B, 100) | Query channel context: 50 PCA AGEA + 50 PCA MERFISH components |
| `p_q` | (B, 3) | Query channel 3-D position (mm, CCF) |
| `e_n` | (B, M, F_ephys) | Ephys features of up to M neighbor channels from other probes |
| `p_n` | (B, M, 3) | Neighbor channel positions (mm, CCF) |
| `mask_nei` | (B, M) | Boolean mask marking valid (non-padded) neighbors |

#### Outputs

| Tensor | Shape | Description |
|--------|-------|-------------|
| `h_q` | (B, 256) | Channel embedding (latent representation) |
| `mu` | (B, F_out) | Predicted ephys feature vector for the query channel |

- **Model**: `ibleatools/src/ephysatlas/spatial_encoder/model.py` (`NeighborInpaintingModel`, `train_hybrid`)
- **Context/data**: `ibleatools/src/ephysatlas/spatial_encoder/utils.py` (`ContextAtlasManager`, `build_channels_plus_emptyvoxels_with_neighbors`)
- **Example**: `ibleatools/examples/inference_spatial_encoder.py`


### 3.2 Encoding volume output
Dense 200 µm atlas volume (≈150 k voxels) per feature; stored and distributed via `iblatlas`.
- **Load example**: `ibleatools/examples/data_load_channels_features.py`
- **Skill**: `ea-load-encoding-volumes`

---

## 4. MERFISH-aware Gaussian Mixture Model (GMM)

Spike waveform distribution model over three interpretable features per neuron
(`tip_val`, `noisy_trough_time_idx`, `trough_val` — defined as `GMM_FEATURES` in `decode_experiment.py`).
K Gaussian components with shared means/covariances; mixture weights vary by context.
NB: there is also a family of models using latents from waveform encoders. For now they are not part of this paper.
Three model variants:

### 4.1 Global GMM (sklearn baseline)
- **Input**: `X` (N, 3) — neuron waveform features
- **Output**: K-component mixture; per-neuron component assignments (N,)

### 4.2 Region-conditioned GMM (`GMM_encode_decode`, `region_prior.py`)

#### Inputs

| Tensor | Shape | Description |
|--------|-------|-------------|
| `X` | (N, 3) | Per-neuron waveform features |
| `X_region` | (N,) int | Brain region index per neuron (R regions total) |

#### Learned parameters: `means` (K, 3), `covariances` (K, 3, 3), `weight` (K, R)

#### Outputs

| Call | Shape | Description |
|------|-------|-------------|
| `score(X, X_region)` | scalar | Average log-likelihood |
| `region_decode(X, channel_idx)` | `nu_c` (C, R) | Per-channel posterior over R regions |
| `generate_data(X_region)` | (N, 3) | Synthesized waveform features |
| `feature_expectation_from_region(r)` | (3,) | Expected feature vector for region r |

### 4.3 MERFISH-conditioned GMM (`GMMEncoder`, `merfish_prior.py`)

#### Inputs

| Tensor | Shape | Description |
|--------|-------|-------------|
| `X` | (N, 3) | Per-neuron waveform features |
| `X_merfish` | (N, C) | Local MERFISH cell-type composition at each neuron's location |

#### Learned parameters: `means` (K, 3), `covariances` (K, 3, 3), conversion matrix `M` (K, C)

`M` is optimized with Adam; mixture weight for neuron i: `weight[i] = softmax(M, dim=0) @ X_merfish[i]`.

#### Outputs

| Call | Shape | Description |
|------|-------|-------------|
| `score(X, X_merfish)` | scalar | Average log-likelihood |
| `feature_expectation_from_merfish(X_merfish)` | (V, 3) | Expected feature per brain voxel |
| `generate_data(X_merfish)` | (V, 3) | Synthesized features per brain voxel |
| `posterior_merfish_type(X, X_merfish)` | (N, T) | Per-neuron posterior over T MERFISH cell types |

- **Code**: `sources/spike_ephys/gmm/merfish_prior.py`
- **Code**: `sources/spike_ephys/gmm/region_prior.py`
- **Code**: `sources/spike_ephys/gmm/decode_experiment.py`
- **Code**: `sources/spike_ephys/gmm/plate_diagram*.py` (model diagrams)
- **Util**: `sources/spike_ephys/utils/waveform_feature.py`

---

## 5. Decoding Models

### 5.1 Channel-level Transformer (probe-level)
Two heads: (a) 12-class Cosmos region classification, (b) 30-class MERFISH cell-type composition.
Baselines: MLP, XGBoost. Ensemble of 15 seeds.
Leave-one-group-out feature ablation.

**Main model**: `DualStreamProbeSegmenter` in `train_probe_segmenter_dualstream.py`.
Two parallel streams bridged by RoPE cross-attention (Q=channels, K/V=neurons, depth axis in µm):
- **Neuron stream**: `NeuronSegmenter` Point Transformer U-Net
- **Channel stream**: `Linear(30→128)` + k×`RoPETransformerEncoderLayer`

#### Inputs

| Tensor | Shape | Source file |
|--------|-------|-------------|
| `channel_pos` | (384, 3) mm probe-frame | `channels.pqt` |
| `channel_feats` | (384, 30) normalized voltage features | `raw_ephys_features_denoised.pqt` |
| `p0` neuron XYZ | (N, 3) mm probe-frame | `good_clusters.pqt` |
| `wvf` waveforms | (N, 128) | `wvf_3dacg/*.npz` |
| `acg` 3D-ACG | (N, 10, 100) | `wvf_3dacg/*.npz` |
| `stpc` | (N, 1000) | `good_stpc.npy` |
| `target_loc` (optional) | (N, 3) bregma mm | `channels.pqt` |

#### Outputs

| Tensor | Shape | Meaning |
|--------|-------|---------|
| `neur_logits` | (N, n_classes) | per-neuron Cosmos region |
| `ch_logits` | (384, n_classes) | per-channel Cosmos region — the localization output |

`n_classes` = 12 Cosmos regions (11 excluding `void`).

#### Training

```bash
python -m spike_ephys.pt_segmentation.train_probe_segmenter_dualstream \
    --npz_dir       /path/to/wvf_3dacg \
    --cell_agg_dir  /path/to/cell_aggregates \
    --channels_pqt  /path/to/channels.pqt \
    --features_pqt  /path/to/raw_ephys_features_denoised.pqt \
    --split_dir     /path/to/train_val_test_03_24 \
    --out_dir       /path/to/output \
    --use_soft_labels --metric ch_f1
```

#### Ensemble evaluation (15 seeds → confusion matrix + per-class IoU/F1)

```bash
python -m spike_ephys.pt_segmentation.eval_ensemble \
    --run_dirs run1/ run2/ ... \
    --out_dir  /path/to/eval_output
```

Outputs: `confusion_ensemble_Nseed.npz`, `test_metrics_ensemble_Nseed.json`.

**Note**: `train_channel_only.py` has a simpler `ChannelPTSegmenter` (channel features only,
no neuron stream) — used as the channel-only ablation baseline.

- **Code**: `sources/spike_ephys/pt_segmentation/model.py` (`NeuronSegmenter` backbone)
- **Code**: `sources/spike_ephys/pt_segmentation/train_probe_segmenter_dualstream.py` (`DualStreamProbeSegmenter`)
- **Code**: `sources/spike_ephys/pt_segmentation/train_channel_only.py` (`ChannelPTSegmenter`, ablation)
- **Code**: `sources/spike_ephys/pt_segmentation/mlp_model.py`
- **Code**: `sources/spike_ephys/pt_segmentation/train.py`
- **Code**: `sources/spike_ephys/pt_segmentation/eval_ensemble.py`
- **Code**: `sources/spike_ephys/pt_segmentation/eval_confusion.py`
- **Code**: `sources/spike_ephys/pt_segmentation/sweep*.py` (hyperparameter search)
- **Code**: `sources/spike_ephys/pt_segmentation/dataset.py`
- **Code**: `sources/ephys_atlas/decoding.py` (Viterbi smoother post-processing)
- **Test**: `sources/tests/test_decoding.py`

### 5.2 Point-Transformer (single-neuron level)
Inputs: per-neuron (x, y, waveform, 3D-ACG, stPC) sets along a probe.
Output: 11-class Cosmos per-neuron prediction.
Baselines: MLP on individual neurons. Ensemble of 5 seeds.

- **Code**: `sources/spike_ephys/pt_segmentation/train_probe_segmenter.py`
- **Code**: `sources/spike_ephys/pt_segmentation/train_probe_segmenter_dualstream.py`
- **Code**: `sources/spike_ephys/pt_segmentation/train_probe_segmenter_v3.py`
- **Code**: `sources/spike_ephys/pt_segmentation/eval_probe_segmenter.py`
- **Code**: `sources/spike_ephys/pt_segmentation/spike_dataset.py`
- **Code**: `sources/spike_ephys/pt_segmentation/eval_spike.py`

---

## 6. Automated Alignment Tool

The alignment tool spans **two repos**: model training in `ibleatools` and the runtime GUI + DTW alignment in `ibl-alignment-gui`.
Active branch: `prediction_models_051526`.

### 6.1 Model training (`ibleatools`)
Training of the confidence transformer on synthetic shifted probes and the encoding backbone.

- `ibleatools/src/ephysatlas/spatial_encoder/model.py`
  (`ProbeSequenceConfidenceTransformer`, `ProbeConfidenceTrainConfig`,
  `train_probe_confidence_model`, `evaluate_probe_confidence_model`,
  `predict_probe_confidence_classes`, `visualize_probe_confidence_prediction`)
- `ibleatools/src/ephysatlas/spatial_encoder/utils.py`
  (`_build_histology_trace_extended_and_aligned_window`, `_make_histology_probe_bank`,
  `_build_shift_based_synthetic_probe_sample`, `SyntheticProbeConfidenceDataset`)
- `ibleatools/src/ephysatlas/regionclassifier.py` (`viterbi`, `infer_regions`)

### 6.2 Desktop GUI (`ibl-alignment-gui`, branch `prediction_models_051526`)
PyQt5 application hosting the alignment workflow, feature inspection, and atlas visualisation.

**Core GUI framework:**
- `ibl-alignment-gui/ibl_alignment_gui/app/` — main window, controller, shank view
- `ibl-alignment-gui/ibl_alignment_gui/handlers/` — alignment, probe, and shank handlers
- `ibl-alignment-gui/ibl_alignment_gui/loaders/` — data, histology, alignment load/upload, geometry, plots
- `ibl-alignment-gui/ibl_alignment_gui/utils/` — Qt widgets, YAML parsing

**Ephys atlas plugins (new on this branch):**
- `ibl-alignment-gui/ibl_alignment_gui/plugins/ephys_atlas/spatial_encoder.py`
  — `AlignmentEngine`, `load_alignment_engine`, `align`, `predict`,
    `build_cost_matrix`, `dynamic_time_warping_debug`,
    `predict_features_at_xyz`, `classify_aligned_probe_channels`
  — S3 model/feature download helpers
- `ibl-alignment-gui/ibl_alignment_gui/plugins/ephys_atlas/inference.py`
  — `InferenceModel`, `predict`, `predict_cumulative`
  — gradient-boosting / random-forest channel region predictor (older model)
- `ibl-alignment-gui/ibl_alignment_gui/plugins/ephys_atlas/_common.py`
  — shared state helpers, feature loading, ONE/S3 utilities
- `ibl-alignment-gui/ibl_alignment_gui/plugins/channel_prediction.py` — channel-level prediction plugin UI
- `ibl-alignment-gui/ibl_alignment_gui/plugins/cluster_features.py` — unit-level feature display plugin

**Launch example:**
- `ibl-alignment-gui/examples/launch_with_local_prediction.py`

**Tests:**
- `ibl-alignment-gui/tests/handlers/`, `tests/loaders/`

**Methods note**: paper §Automatic probe localizer still says "random forest details — TODO".
DTW is implemented in `spatial_encoder.py:dynamic_time_warping_debug`. Methods section needs full rewrite.

---

## 7. Prominent Features / Feature Importance Analysis

KS-test and information-gain analysis to rank features by brain-region discriminability.
Region-pair analyses, entropy/Gini metrics.

- **Code**: `sources/prominent_features/`
- **Code**: `sources/elts/02_compute_info_gain_region_pair.py`
- **Code**: `sources/elts/02b_compute_ks_test_region_pair.py`
- **Code**: `sources/ephys_atlas/feature_information.py`
- **Code**: `sources/ephys_atlas/entropy.py`
- **Test**: `sources/tests/test_feature_information.py`

---

## 8. Website / Interactive Visualisation

**Repo**: `ephys-atlas-web/`
Deployed as a static frontend (plain ES modules, no framework) + Flask features API.

### 8.1 Docs / notebooks
- `ephys-atlas-web/docs/atlas_website_getting_started.ipynb`
- `ephys-atlas-web/docs/atlas_website_preparing_your_data.ipynb`
- `ephys-atlas-web/docs/atlas_website_using_the_API.ipynb`
- `ephys-atlas-web/docs/atlas_website_using_the_website.ipynb`

---

## 9. External Packages / Repos to Review

| Package | Role | Repo |
|---------|------|------|
| `iblatlas` | AGEA volumes, MERFISH volumes, encoding volumes, atlas API | `int-brain-lab/iblatlas` |
| `ibl-neuropixel` | AP/LFP pre-processing, destriping, waveform extraction | `int-brain-lab/ibl-neuropixel` |
| `ibl-sorter` | Spike sorting pipeline | `int-brain-lab/ibl-sorter` |
| `dartsort` | Spike detection + denoising used for channel waveform features | external |
| `ONE` / `Alyx` | Data access layer for IBL sessions | `int-brain-lab/ONE` |
| `ibleatools` | ELT tools for large-scale feature jobs | local |

---

## 10. Open Questions / Paper TODOs to Resolve

1. **Methods §Datasets** — session selection criteria and QC text is a placeholder ("how were sessions selected…").
2. **Methods §Automatic probe localizer** — currently "random forest details (Olivier + Renata…)"; needs to describe DTW.
3. **Abstract / Results** — XXXX/XXX placeholders for recording counts.
4. **Alignment evaluation** — YYYY µm mean error and ZZZ/WWW accuracy values still missing.
5. **Decoding at single-neuron level** — figure label for PT figure is incomplete (no `\label{fig:ephys-atlas:pt}`).
6. Decide which earlier decoders (hackathon RF, HMM, CEBRA) to include or move to archive.
