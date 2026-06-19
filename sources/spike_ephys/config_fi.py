COSMOS_SOFT_BOUNDARY_PATH = (
    "/mnt/sdceph/users/hyu10/ephys-atlas/NEMO/soft_boundaries.npz"
)
# DRACO_SOFT_BOUNDARY_PATH = (
#     "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/soft_boundaries_Draco.npy"
# )
DRACO_SOFT_BOUNDARY_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_draco/probe_localizer/soft_boundaries_Draco.npy"

# GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/soft_boundaries_greedy_parcellation.npy"
# GREEDY_PARCELLATION_NPZ_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/soft_boundaries_greedy_parcellation_meta.npz"

GREEDY_PARCELLATION_SOFT_BOUNDARY_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_greedy/probe_localizer/soft_boundaries_greedy_parcellation.npy"
GREEDY_PARCELLATION_NPZ_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_greedy/probe_localizer/soft_boundaries_greedy_parcellation_meta.npz"

# DRACO_NPZ_PATH = (
#     "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/soft_boundaries_Draco_meta.npz"
# )
DRACO_NPZ_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_draco/probe_localizer/soft_boundaries_Draco_meta.npz"
HISTOLOLOGY_DIR = "/mnt/sdceph/users/ibl/data/histology"


DRACO_COSMOS_MAP_PATH = (
    "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/Draco_Cosmos_map.json"
)
LOCAL_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas"

# COSMOS_PRED_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/predictions_Cosmos_with_micromanipulator_with_void.pqt"
# DRACO_PRED_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/2024_W50/voltage_features_with_predictions_Draco.pqt"
GREEDY_PARCELLATION_PRED_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/greedy_parcellation_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue.pqt"
COSMOS_PRED_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue.pqt"
DRACO_PRED_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue.pqt"

GREEDY_PARCELLATION_PRED_WO_TARGET_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/greedy_parcellation_predictions_with_voltage_features_depthTrue_resampleFalse.pqt"
# COSMOS_PRED_WO_TARGET_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/Cosmos_predictions_with_voltage_features_depthTrue_resampleFalse.pqt"
COSMOS_PRED_WO_TARGET_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/filtered_wo_target/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetFalse_tiltFalse_filterTrue_lateralityFalse_copyFalse.pqt"
DRACO_PRED_WO_TARGET_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/Draco_predictions_with_voltage_features_depthTrue_resampleFalse.pqt"


# GREEDY_PARCELLATION_W_FILTERED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/greedy_parcellation_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltTrue_filterTrue.pqt"
GREEDY_PARCELLATION_W_FILTERED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_greedy/greedy_parcellation_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue.pqt"
# COSMOS_W_FILTERED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltTrue_filterTrue.pqt"
COSMOS_W_FILTERED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue.pqt"
DRACO_W_FILTERED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_draco/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue.pqt"

COSMOS_W_FILTERED_LATERALITY_CORRECTED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions/Cosmos_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityTrue_copyTrue.pqt"
DRACO_W_FILTERED_LATERALITY_CORRECTED_DATA_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/cleaned_up_insertions_draco/Draco_predictions_with_voltage_features_depthFalse_resampleFalse_reweightTrue_targetTrue_tiltFalse_filterTrue_lateralityTrue_copyTrue.pqt"
PATH_FEATURES = "/mnt/sdceph/users/hyu10/ephys-atlas/2024_W50"
FEATURE_LIST = [
    "raw_ap",
    "raw_lf",
    "raw_lf_csd",
    "localisation",
    "waveforms",
]


OUTPUT_DIR = "/mnt/home/hyu10/ceph/ephys-atlas/probe_localizer"

BAD_INSERTION_LIST_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/ea_bad_pids.json"

# precomputed waveform templates, matched in order
WAVEMAP_PATH = "/mnt/sdceph/users/hyu10/analysis/wavemap_uuids.parquet"
MULTI_CHANNEL_PATH = "/mnt/home/hyu10/ceph/GMM_experiments/multCH_wfs.npy"

# precomputed waveform templates with the new spike sorting results, shared by Alon 0n 1/21/2025
ALON_WVF_PATH = "/mnt/home/hyu10/ceph/ephys-atlas/test_pipeline_w_NEMO/all_waveforms_vintage_W52_filtered_label_0p666.npz"

# ALON train-val-test
TRAIN_VAL_TEST_PID_DIR = (
    "/mnt/home/hyu10/ceph/ephys-atlas/test_pipeline_w_NEMO/train_val_test"
)

# NP1 geometry (used in waveform localization)
GEOM_PATH = "/mnt/sdceph/users/hyu10/analysis/NP1_geom.npy"


# overlap pid files
OVERLAP_PID_PATH = "/mnt/sdceph/users/hyu10/ephys-atlas/waveform_pids.json"
