"""
Config for NCSA Delta cluster.
Usage: copy over config.py or set EPHYS_ATLAS_CONFIG=delta before importing.
"""

_DATA = "/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/ea_active/agg_full"
_PROJ = "/projects/bdeu/hyu12/Han/ephys-atlas"

_SOFT = "/projects/bdeu/hyu12/data/soft_boundaries"

COSMOS_SOFT_BOUNDARY_PATH = f"{_SOFT}/soft_boundaries_Cosmos.npz"
DRACO_SOFT_BOUNDARY_PATH = f"{_SOFT}/probe_localizer_draco/soft_boundaries_Draco.npy"

GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH = f"{_SOFT}/probe_localizer_greedy/soft_boundaries_greedy_parcellation.npy"
GREEDY_PARCELLATION_NPZ_PATH = f"{_SOFT}/probe_localizer_greedy/soft_boundaries_greedy_parcellation_meta.npz"

DRACO_NPZ_PATH = f"{_SOFT}/probe_localizer_draco/soft_boundaries_Draco_meta.npz"
HISTOLOLOGY_DIR = f"{_DATA}/histology"

DRACO_COSMOS_MAP_PATH = f"{_DATA}/probe_localizer/Draco_Cosmos_map.json"
LOCAL_DATA_PATH = _DATA

GREEDY_PARCELLATION_PRED_PATH = f"{_DATA}/probe_localizer/parcellation_test/greedy_parcellation_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterFalse_lateralityFalse_copyFalse.pqt"
COSMOS_PRED_PATH = f"{_DATA}/probe_localizer/parcellation_test/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterFalse_lateralityFalse_copyFalse.pqt"
DRACO_PRED_PATH = f"{_DATA}/probe_localizer/parcellation_test/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterFalse_lateralityFalse_copyFalse.pqt"

GREEDY_PARCELLATION_PRED_WO_TARGET_PATH = f"{_DATA}/probe_localizer/parcellation_test/greedy_parcellation_predictions_with_voltage_features_depthTrue_resampleFalse.pqt"
COSMOS_PRED_WO_TARGET_PATH = f"{_DATA}/filtered_wo_target/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetFalse_tiltFalse_filterTrue_lateralityFalse_copyFalse.pqt"
DRACO_PRED_WO_TARGET_PATH = f"{_DATA}/probe_localizer/parcellation_test/Draco_predictions_with_voltage_features_depthTrue_resampleFalse.pqt"

GREEDY_PARCELLATION_W_FILTERED_DATA_PATH = f"{_DATA}/cleaned_up_insertions_greedy/greedy_parcellation_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityFalse_copyFalse.pqt"
COSMOS_W_FILTERED_DATA_PATH = f"{_DATA}/cleaned_up_insertions/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityFalse_copyFalse.pqt"
DRACO_W_FILTERED_DATA_PATH = f"{_DATA}/cleaned_up_insertions_draco/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityFalse_copyFalse.pqt"

COSMOS_W_FILTERED_LATERALITY_CORRECTED_DATA_PATH = f"{_DATA}/cleaned_up_insertions/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityTrue_copyTrue.pqt"
DRACO_W_FILTERED_LATERALITY_CORRECTED_DATA_PATH = f"{_DATA}/cleaned_up_insertions_draco/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityTrue_copyTrue.pqt"
PATH_FEATURES = f"{_DATA}/2024_W50"
FEATURE_LIST = [
    "raw_ap",
    "raw_lf",
    "raw_lf_csd",
    "localisation",
    "waveforms",
]

OUTPUT_DIR = f"{_DATA}/probe_localizer"

BAD_INSERTION_LIST_PATH = f"{_DATA}/ea_bad_pids.json"

# precomputed waveform templates
WAVEMAP_PATH = f"{_DATA}/analysis/wavemap_uuids.parquet"
MULTI_CHANNEL_PATH = f"{_DATA}/GMM_experiments/multCH_wfs.npy"

# new spike sorting waveforms
ALON_WVF_PATH = f"{_DATA}/test_pipeline_w_NEMO/all_waveforms_ibl_curated.npz"

# train-val-test split
TRAIN_VAL_TEST_PID_DIR = f"{_DATA}/test_pipeline_w_NEMO/train_val_test_03_24"

# NP1 geometry
GEOM_PATH = f"{_DATA}/analysis/NP1_geom.npy"

# overlap pid files
OVERLAP_PID_PATH = f"{_DATA}/waveform_pids.json"
