# paper-ephys-atlas
Code related to the electrophysiology atlas paper

## Getting started

To get the features dataframe needed to train models, see [the loading example](sources/examples/00_load_clusters_tables.py)

To get a naive example of decoding model out of ephys features, see [a raw ephys decoder](sources/decoding/raw_ephys_decodes_regions.py)

## Models (`spike_ephys`)

The [`sources/spike_ephys/`](sources/spike_ephys) package holds the model code: MERFISH GMM encoders (`gmm/`), the Point Transformer region segmenter (`pt_segmentation/`), XGBoost/NN region classifiers (`classifier/`), greedy parcellation (`parcellation/`), and the inverse probe localizer / CRF (`localizer/`). It builds on the local `ephys_atlas` package (`anatomy`, `features`, `data`).

Only the code is version-controlled. Trained weights and large run artifacts (`.pth`, `.pkl`, checkpoints) are not committed — they live outside the repo (e.g. under the data directory) and must be supplied locally to run inference.


## Interpolation models (channel and unit level)

The channel-level interpolation model (spatial encoder) predicts the electrophysiological features
expected at a brain position; the unit-level model predicts the putative cell-type composition and
waveform phenotype of the units recorded there (a hierarchical Gaussian mixture of putative cell
types and their sub-types, whose weights depend on the molecular context at the position). Their source code lives in
[`ibleatools`](https://github.com/int-brain-lab/ibleatools) (`ephysatlas.spatial_encoder`,
`ephysatlas.unit_level_encoder`); this repository holds the code that uses them:

| | |
|---|---|
| `scripts/run_channel_model.py` | train + publish (`--mode train`, `--no-upload` to keep it local) or try out (default) the channel-level model |
| `scripts/run_unit_model.py` | the same for the unit-level model |
| `scripts/figures/` | the paper figures, one script per figure, named after it; its PDF takes the script's name (`export_arxiv_figures.py` copies them to the Overleaf folder under the same names) |
| `scripts/unit_science/` | the putative cell types figure: the putative cell types against MERFISH classes and ground-truth cerebellar neurons |
| `scripts/generate_dense_ephys_atlas_50um.py` | the dense 50 µm channel-level atlas (HDF5) |
| `scripts/make_release_split.py` | the automatic split of a release (before and after the QC) |
| `scripts/interpolation_evaluation/` | held-out accuracy of the interpolation: ceiling, smoothing, sampling density, five-fold cross-validation, the interpolation-methods table |
| `scripts/qc_retraining/` | the channel-level model retrained per QC level (STAR Methods, Choice of the level) |
| `scripts/single_model/` | one model for both localization settings (STAR Methods) |
| `scripts/unit_models/ae_dim_sweep/` | reconstruction against the autoencoders' code size |
| `scripts/mouse_cohort.py` | the mice of the release and the sex checks (STAR Methods, Mice) |
| `scripts/dataset_numbers.py`, `scripts/paper_numbers.py` | every number of the text, from the outputs above |
| `scripts/prediction_options.py` | held-out R2 by tissue with and without the prediction options of the released model (STAR Methods, Neighborhood-Aware Architecture) |

Every script loads the published models from the Hugging Face Hub
(`int-brain-lab/ea-encoder-channel` and `int-brain-lab/ea-encoder-unit` at their version tag, e.g. `0.0.1`;
see `scripts/figures/_release.py`) with `ephysatlas.load_pretrained`; the figures use
a local unit release written by `run_unit_model.py --mode train --no-upload` when present. Downloads go to `~/ephys-atlas/data` and outputs (releases,
figures, diagnostics) to `~/ephys-atlas/results`, outside the repository; set the
`EPHYS_ATLAS_DATA_DIR` / `EPHYS_ATLAS_RESULTS_DIR` environment variables to move them. Run the figure
scripts from `scripts/figures/`, which holds their shared helpers (`_release.py`,
`unit_level_vis.py`).

## Configuration instructions
The configuration file is located in `config-ephys-atlas.yaml`.
It contains local data storage paths and some parameters for the analysis. To avoid committing changes to this file, it is ignored by git. To make changes to the configuration, copy the template file and edit the copy:

```bash
cp config-ephys-atlas.template.yaml config-ephys-atlas.yaml
```


## Install instructions
Clone the repository
```bash
git clone https://github.com/int-brain-lab/paper-ephys-atlas.git
```

Activate your environment of choice (usually a conda `iblenv` as described here: https://github.com/int-brain-lab/iblenv). It needs Python 3.12 or newer, as ibleatools does.
```bash
conda activate iblenv
```

Cd into the repository and install in-place
```bash
cd paper-ephys-atlas
pip install -e .
```


## Download the features table
The features table is stored with our aggregates dataset as part of IBL data. To download it, run the following commands in Python:
```python
from pathlib import Path
from one.api import ONE
import ephys_atlas.data

LOCAL_DATA_PATH = Path.home().joinpath("Downloads")
LABEL = "2024_W50"  # or put "latest"
one = ONE(base_url="https://alyx.internationalbrainlab.org", mode='local')
df_raw_features, df_clusters, df_channels, df_probes = ephys_atlas.data.download_tables(label=LABEL, local_path=LOCAL_DATA_PATH, one=one)
```
