# Putative cell types of the unit-level model (the putative cell types figure)

The putative cell types figure relates the 30 putative cell types (the types of the hierarchical mixture) of the released
unit-level model to the transcriptomic classes of the cellular atlas (MERFISH) and to the ground-truth
cerebellar neurons of the C4 database (Beau et al., 2025). The unit model is the release
`UNIT_MODEL` at `UNIT_MODEL_REVISION` of `scripts/figures/_release.py` (its local release directory
when present, else the Hugging Face Hub); intermediate arrays go to
`RESULTS_DIR/unit_science/data`, the C4 arrays to `RESULTS_DIR/unit_science/c4` and the figure to
`RESULTS_DIR/unit_science/figs/putative_merfish_c4.pdf`.

Run from this folder, in order:

1. MERFISH correspondence (panel a)
   - `s00_build_unit_table.py` -- every unit's split, position, type and sub-type, type posteriors
     and log densities, and the type weights at its position.
   - `s05_unit_acg_features.py` -- ACG and population-coupling summaries per unit.
   - `s10_merfish_composition.py` -- MERFISH class composition at each unit (model-independent).
   - `s13_class_deconvolution_neuronal.py` -- the latent-class model on the 29 neuronal classes,
     penalties chosen on the validation units.
   - `s14_putative_type_purity.py` -- posterior class of every unit and each type's main region.
2. C4 ground truth (panels b-f); the C4 databases (`C4_database_hull_labelled.h5`,
   `C4_database_hausser.h5`) are read from `DATA_DIR/c4` (`~/ephys-atlas/data/c4`)
   - `c4/c4_00_condense.py` -- condenses the databases to the units and spikes that are used.
   - `c4/c4_01_extract_labelled.py` -- waveforms and spike trains in the IBL conventions.
   - `c4/c4_02_acg3d_linear.py` -- 3D ACGs (an environment with spikeinterface).
   - `c4/c4_05_stpc.py` -- population coupling where a population was recorded (most units have
     none, so the figure uses the waveform and ACG latents).
   - `c4/c4_03_encode_analyze.py` -- encodes the units with the released model, assigns them to its
     types and classifies them (leave-one-unit-out, as in C4).
   - `c4/c4_04_umap_figure.py` -- UMAP of the latents (an environment with umap-learn).
3. `fig_merfish_c4.py` -- the figure.

Steps 1 and 2 take a few minutes each, except `c4_00` and `c4_02` (about an hour each, once).
