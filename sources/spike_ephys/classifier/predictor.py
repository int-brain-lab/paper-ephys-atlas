from collections import defaultdict
from pathlib import Path
import logging
import random
import pandas as pd
import numpy as np
import json
from imblearn.over_sampling import RandomOverSampler
from typing import List, Optional, Tuple
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
import torch
import torch.nn as nn
import torch.nn.functional as F
import optuna
from iblutil.numerical import ismember
import ephys_atlas.features
import ephys_atlas.anatomy
import ephys_atlas.data
import ephysatlas.features
from ephysatlas.data import read_features_from_disk
from spike_ephys.config import LOCAL_DATA_PATH, FEATURE_LIST, BAD_INSERTION_LIST_PATH
from spike_ephys.localizer.data_synthesis import SyntheticDataGenerator
from spike_ephys.localizer.end_to_end import ChannelClassifier, ProbeTransformer
from anytree.importer import JsonImporter

logger = logging.getLogger(__name__)


def soft_cross_entropy(logits, soft_targets, class_weights=None):
    """CE loss with soft probability targets and optional per-class weighting."""
    log_probs = torch.log_softmax(logits, dim=-1)
    per_sample = -(soft_targets * log_probs).sum(dim=-1)
    if class_weights is not None:
        sample_w = (soft_targets * class_weights.unsqueeze(0)).sum(dim=-1)
        return (per_sample * sample_w).mean()
    return per_sample.mean()


class Predictor:
    def __init__(
        self,
        hparams,
        local_data_path: str = LOCAL_DATA_PATH,
        feature_list: Optional[List[str]] = None,
    ):
        """
        Constructor for the Predictor class
        """
        if feature_list is None:
            feature_list = list(FEATURE_LIST)
        self.data_version = hparams["data_version"]
        self.n_folds = hparams["n_folds"]
        self.seed = hparams["seed"]
        self.oversample = hparams["oversample"]
        self.reweight = hparams["reweight"]
        self.tilt_correction = hparams["tilt_correction"]
        assert not (self.oversample and self.reweight)
        self.save_dir = Path(hparams["save_dir"])
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.probe_geom = hparams["probe_geom"]
        # Directory holding this vintage's feature tables. Optional: when set, load_data reads it
        # with ephysatlas.data.read_features_from_disk instead of assembling the tables by hand.
        self.features_dir = hparams.get("features_dir")

        self.add_depth = hparams["add_depth"]
        self.drop_feature = hparams.get("drop_feature", None)
        self.add_target = hparams["add_target"]
        self.laterality_correct = hparams["laterality_correct"]
        self.laterality_copy = hparams["laterality_copy"]
        self.add_synthetic_data = hparams["add_synthetic_data"]
        self.n_synthetic_probes = hparams.get("n_synthetic_probes", 100)

        # Model type: "xgboost", "nn", or "transformer"
        self.model_type = hparams.get("model_type", "xgboost")
        # NN-specific hparams
        self.hidden_dims = hparams.get("hidden_dims", [512, 256, 128])
        self.dropout = hparams.get("dropout", 0.3)
        # Transformer-specific hparams
        self.d_model = hparams.get("d_model", 128)
        self.n_heads = hparams.get("n_heads", 4)
        self.n_transformer_layers = hparams.get("n_transformer_layers", 4)
        self.probe_batch_size = hparams.get("probe_batch_size", 8)
        self.nn_lr = hparams.get("nn_lr", 1e-3)
        self.nn_epochs = hparams.get("nn_epochs", 200)
        self.nn_patience = hparams.get("nn_patience", 20)
        self.nn_batch_size = hparams.get("nn_batch_size", 512)
        self.nn_weight_decay = hparams.get("nn_weight_decay", 1e-4)
        self.temperature = hparams.get("temperature", 1.0)
        self.hierarchy_weight = hparams.get("hierarchy_weight", 0.0)
        self.coarse_mapping = hparams.get("coarse_mapping", "Cosmos")
        self.use_soft_labels = hparams.get("use_soft_labels", False)
        self.merfish_weight = hparams.get("merfish_weight", 0.0)
        self.merfish_level = hparams.get("merfish_level", "class")
        self.merfish_only = hparams.get("merfish_only", False)
        self.no_ct_weighting = hparams.get("no_ct_weighting", False)
        if self.merfish_only and self.merfish_weight == 0.0:
            self.merfish_weight = 1.0  # default weight when merfish_only
        # XGBoost hparams (used when --tune_hyperparams is off; pass after Optuna).
        self.xgb_params = {k: hparams[k] for k in (
            "xgb_max_depth", "xgb_learning_rate", "xgb_subsample",
            "xgb_colsample_bytree", "xgb_n_estimators",
        ) if hparams.get(k) is not None}
        # Strip "xgb_" prefix for XGBClassifier kwargs.
        self.xgb_params = {k[4:]: v for k, v in self.xgb_params.items()}
        self.ba = ephys_atlas.anatomy.EncodingAtlas()
        print("Loading brain atlas...")

        if hparams["mapping"] == "greedy_parcellation":
            self.add_mapping(hparams["parcellation_path"], hparams["threshold"])
        elif hparams["mapping"] == "Draco":
            from spike_ephys.data.region_parcellation import get_Draco_id
            draco_ids = get_Draco_id(self.ba.regions)
            self.ba.regions.mappings["Draco"] = (
                self.ba.regions._mapping_from_regions_list(
                    np.array(draco_ids), lateralize=False
                )
            )
        elif hparams["mapping"] == "Lyra":
            from spike_ephys.data.region_parcellation import get_Lyra_id
            lyra_ids = get_Lyra_id()
            self.ba.regions.mappings["Lyra"] = (
                self.ba.regions._mapping_from_regions_list(
                    np.array(lyra_ids), lateralize=False
                )
            )
        assert hparams["mapping"] in self.ba.regions.mappings.keys()

        self.mapping = hparams["mapping"]
        self.filter_data = hparams["filter_data"]
        self.use_preset_split = hparams.get("use_preset_split", False)
        self.split_dir = hparams.get("split_dir", None)
        self.tune_hyperparams = hparams.get("tune_hyperparams", False)
        self.n_optuna_trials = hparams.get("n_optuna_trials", 50)
        print("Loading data...")
        self.load_data(local_data_path, feature_list)
        if self.use_preset_split:
            print("Loading preset train/val/test split...")
            self.load_preset_split()
            if self.use_soft_labels:
                self._drop_non_brain_classes()
        else:
            print("Getting cross-validation folds...")
            self.get_cross_validation_folds()

    def _register_mapping(self, ba):
        """Register the current mapping on a plain AllenAtlas if it's not built-in."""
        if self.mapping not in ba.regions.mappings:
            if self.mapping == "Lyra":
                from spike_ephys.data.region_parcellation import get_Lyra_id
                ba.regions.mappings["Lyra"] = ba.regions._mapping_from_regions_list(
                    np.array(get_Lyra_id()), lateralize=False
                )
            elif self.mapping == "Draco":
                from spike_ephys.data.region_parcellation import get_Draco_id
                ba.regions.mappings["Draco"] = ba.regions._mapping_from_regions_list(
                    np.array(get_Draco_id(ba.regions)), lateralize=False
                )

    def add_mapping(self, parcellation_path: str, threshold: float) -> None:
        """
        Add a mapping to the brain atlas defined by the hierachical parcellation
        """
        importer = JsonImporter()
        with open(parcellation_path, "r") as f:
            root = importer.read(f)
        regions_included = self.dfs_high_edge_list(root, threshold)
        region_list = self.ba.regions.acronym2id(regions_included, mapping="Allen")
        mapping = self.ba.regions._mapping_from_regions_list(region_list)
        self.ba.regions.mappings["greedy_parcellation"] = mapping

    def dfs_high_edge_list(self, node, threshold=0.6, visited=None, result=None):
        if visited is None:
            visited = set()
        if result is None:
            result = []

        visited.add(node)
        result.append(node.name)

        for child in node.children:
            if (
                hasattr(child, "edge_value")
                and child.edge_value > threshold
                and child not in visited
            ):
                self.dfs_high_edge_list(child, threshold, visited, result)

        return result

    def load_data(
        self,
        local_data_path: str = LOCAL_DATA_PATH,
        feature_list: Optional[list] = None,
    ) -> None:
        """
        Load the data
        """
        if feature_list is None:
            feature_list = list(FEATURE_LIST)

        if self.features_dir is not None:
            # The caller resolved the vintage's feature directory, downloading it if it was not
            # already on disk -- see sources/training/train_probe_transformer.py.
            # read_features_from_disk merges channels.pqt and channels_labels.pqt, derives the
            # Allen/Cosmos/Beryl ids and applies the alpha outlier treatment, so the manual
            # merges in the branch below are not needed on this path.
            df_features = read_features_from_disk(
                Path(self.features_dir), brain_atlas=self.ba
            )
        else:
            # The original loader, kept for callers that pass no `features_dir`. It is also the
            # only path that honours `filter_data` and `tilt_correction`, which
            # read_features_from_disk has no equivalent for.
            load_path = Path(local_data_path) / self.data_version

            df_features = pd.read_parquet(load_path / "raw_ephys_features_denoised.pqt")

            if self.filter_data:
                with open(BAD_INSERTION_LIST_PATH, "r") as f:
                    bad_insertion_list = json.load(f)
                df_features = df_features[
                    ~df_features.index.get_level_values(0).isin(bad_insertion_list)
                ]

            if self.tilt_correction:
                channel_df_path = load_path / "channels_tilt.pqt"
            else:
                channel_df_path = load_path / "channels.pqt"
            df_features = df_features.merge(
                pd.read_parquet(channel_df_path),
                how="inner",
                right_index=True,
                left_index=True,
            )
            df_features = df_features.merge(
                pd.read_parquet(load_path / "channels_labels.pqt").fillna(0),
                how="inner",
                right_index=True,
                left_index=True,
            )

        if "spike_width_secs" in df_features.columns:
            # Recent denoised tables (e.g. 2026_W39) went through remap_waveform_shape_features
            # and carry extra LF/CSD columns, so the old schema names 6 waveform columns that no
            # longer exist. Take the names from the installed ephysatlas schema for those tables,
            # minus the probe-layout columns: channel position is a separate model input.
            x_list = [
                c for c in ephysatlas.features.ModelDenoisedFeatures.to_schema().columns
                if c not in ("channel", "axial_um", "lateral_um", "channel_labels")
            ]
            if self.add_target:
                x_list += ephys_atlas.features.voltage_features_set(["micro-manipulator"])
        else:
            # Older vintages: the original schema-based list
            if self.add_target:
                feature_list.append("micro-manipulator")
            x_list = ephys_atlas.features.voltage_features_set(feature_list)

        # Channel outside the brain (channel_labels == 3, from read_features_from_disk), as the
        # XGBoost region classifier uses it
        x_list = sorted(set(x_list) | {"outside"})

        # Intersect with what the table actually holds: the feature schema evolves across
        # vintages, and df_features.loc[:, x_list] raises a KeyError on any column this vintage
        # does not carry. Logged rather than silent -- a shorter feature vector is a different
        # model and is not comparable across runs.
        absent = [feat for feat in x_list if feat not in df_features.columns]
        if absent:
            logger.warning(
                f"{len(absent)} feature(s) declared by the schema are absent from the "
                f"table and will be skipped: {absent}"
            )
            x_list = [feat for feat in x_list if feat in df_features.columns]
        logger.info(f"n_features={len(x_list)}")

        if self.drop_feature is not None:
            drop_set = {s.strip() for s in str(self.drop_feature).split(",") if s.strip()}
            missing = drop_set - set(x_list)
            assert not missing, f"drop_feature(s) not in x_list: {missing}"
            x_list = [f for f in x_list if f not in drop_set]
            print(f"[LOFO] Dropped {len(drop_set)} feature(s): {sorted(drop_set)}; "
                  f"n_features={len(x_list)}")

        # synthesized data feature list (without target coords)
        self.x_list_synth = [
            feat for feat in x_list if feat not in ["x_target", "y_target", "z_target"]
        ]
        self.synth_feature_indices = [
            i
            for i, feat in enumerate(x_list)
            if feat in ["x_target", "y_target", "z_target"]
        ]

        if self.add_depth:
            if self.probe_geom == "NP1":
                depths = np.arange(0, 3840, 20).repeat(2) / 1e6
            else:
                raise ValueError("Probe geometry not implemented yet!")
            df_features["depth"] = depths[df_features.index.get_level_values(1)]
            x_list.append("depth")

        # x_list is final here (add_depth may have appended to it). Recorded on the instance so
        # the published manifest can name the exact features, in order, the weights were fit on.
        self.x_list = list(x_list)

        if self.laterality_correct and (not self.laterality_copy):
            x_target = df_features["x_target"].values
            x_target_corrected = -np.abs(x_target)
            df_features["x_target"] = x_target_corrected

        # Drop channels carrying any non-finite feature. The z-scoring in the fit_fold methods
        # uses ndarray.mean/std, which propagate NaN, so a single bad channel turns that feature
        # column into NaN for *every* probe and the loss is NaN from the first epoch.
        finite = np.isfinite(df_features.loc[:, x_list].to_numpy(dtype=float)).all(axis=1)
        if not finite.all():
            logger.warning(
                f"dropping {int((~finite).sum())} channel(s) with NaN/Inf features "
                f"({df_features.index.get_level_values(0)[~finite].nunique()} PIDs affected)"
            )
            df_features = df_features[finite]

        self.pids = df_features.index.get_level_values(0)
        self.X = df_features.loc[:, x_list].to_numpy(dtype=float)
        self.xyz_m = df_features.loc[:, ["x", "y", "z"]].values.copy()  # metres
        self.x_target_idx = x_list.index("x_target") if "x_target" in x_list else None
        self.allen_aids = self.ba.get_labels(
            df_features.loc[:, ["x", "y", "z"]].values, mode="clip"
        )
        remapped_labels = self.ba.regions.remap(self.allen_aids, "Allen", self.mapping)
        id_name = self.mapping + "_id"
        id_acronym = self.mapping + "_acronym"
        df_features[id_name] = remapped_labels
        df_features[id_acronym] = self.ba.regions.id2acronym(
            remapped_labels, mapping=self.mapping
        )
        self.labels, self.y = np.unique(remapped_labels, return_inverse=True)
        self.n_classes = len(np.unique(self.y))
        self.agg_matrix = None
        self.df = df_features

    def filter_small_classes(self) -> None:
        """
        Filter out classes with pids less than n_fold
        """
        unique_classes = np.unique(self.y)
        pid_counts = np.zeros_like(unique_classes)
        for i, c in enumerate(unique_classes):
            pid_counts[i] = np.unique(self.pids[self.y == c]).size

        small_classes = self.labels[pid_counts < self.n_folds]
        mask = np.isin(self.y, small_classes)
        self.X = self.X[~mask]
        self.y = self.y[~mask]
        self.pids = self.pids[~mask]

    def get_cross_validation_folds(self) -> None:
        """
        Get cross-validation folds with bounded retry on seed failure
        """
        unique_pids = np.unique(self.pids)
        unique_classes = np.unique(self.y)

        pid_counts = np.zeros_like(unique_classes)
        for i, c in enumerate(unique_classes):
            pid_counts[i] = np.unique(self.pids[self.y == c]).size

        id_name = self.mapping + "_id"
        id_acronym = self.mapping + "_acronym"

        # filter classes with less than n_fold*3 pids
        keep_classes = unique_classes[pid_counts >= self.n_folds * 3]
        print(
            f"Keeping {len(keep_classes)} classes with at least {self.n_folds * 3} pids"
        )
        mapping = self.ba.regions._mapping_from_regions_list(self.labels[keep_classes])
        self.ba.regions.mappings[self.mapping] = mapping

        self.df[id_name] = self.ba.regions.remap(self.allen_aids, "Allen", self.mapping)
        self.df[id_acronym] = self.ba.regions.id2acronym(
            self.df[id_name], mapping=self.mapping
        )

        self.labels, self.y = np.unique(
            self.df[id_name].values,
            return_inverse=True,
        )

        unique_classes = np.unique(self.y)

        max_retries = 10
        for attempt in range(max_retries):
            # Group pids by the set of classes they contain
            pid_class_map = {}
            for pid in unique_pids:
                pid_classes = np.unique(self.y[self.pids == pid])
                pid_class_map[pid] = pid_classes

            # For each class, collect pids that include it
            class_pid_map = defaultdict(list)
            for pid, classes in pid_class_map.items():
                for c in classes:
                    class_pid_map[c].append(pid)

            # Shuffle pids within each class
            for c in class_pid_map:
                class_pid_map[c] = list(set(class_pid_map[c]))
                np.random.seed(self.seed)
                np.random.shuffle(class_pid_map[c])

            # Initialize folds
            folds = [[] for _ in range(self.n_folds)]
            pid_used = set()

            # Distribute pids for each class to folds round-robin
            for c in unique_classes:
                pids_for_class = class_pid_map[c]
                for i, pid in enumerate(pids_for_class):
                    if pid not in pid_used:
                        folds[i % self.n_folds].append(pid)
                        pid_used.add(pid)

            # Add remaining pids
            for pid in unique_pids:
                if pid not in pid_used:
                    min_fold = min(folds, key=len)
                    min_fold.append(pid)
                    pid_used.add(pid)

            # Assign fold indices
            fold_indices = {}
            for i, fold in enumerate(folds):
                for pid in fold:
                    fold_indices[pid] = i

            ifold = np.array([fold_indices[pid] for pid in self.pids])

            # Sanity check: each fold contains all classes
            all_valid = True
            for i in range(self.n_folds):
                classes_in_fold = np.unique(self.y[ifold == i])
                print(f"{len(classes_in_fold)} classes in fold {i}")
                if not set(unique_classes).issubset(set(classes_in_fold)):
                    all_valid = False
                    break

            if all_valid:
                self.ifold = ifold
                return

            self.seed += 1
            print(f"Seed {self.seed - 1} failed, retrying with seed {self.seed}...")

        raise RuntimeError(
            f"Could not find valid folds after {max_retries} attempts"
        )

    def load_preset_split(self) -> None:
        """
        Load fixed train/val/test PID lists.
        If tune_hyperparams is enabled, keep train and val separate for Optuna tuning.
        Otherwise, combine train+val for training.
        Filter small classes based on a minimum PID threshold.
        """
        split_dir = Path(self.split_dir)
        train_pids = np.loadtxt(split_dir / "train.txt", dtype=str)
        val_pids = np.loadtxt(split_dir / "val.txt", dtype=str)
        test_pids = np.loadtxt(split_dir / "test.txt", dtype=str)

        # Deduplicate: remove val/test PIDs from train
        val_set = set(val_pids)
        test_set = set(test_pids)
        train_pids = np.array([p for p in train_pids if p not in val_set and p not in test_set])

        trainval_pids = np.concatenate([train_pids, val_pids])

        # filter to only include PIDs present in the split files
        all_split_pids = set(trainval_pids) | set(test_pids)
        in_split = np.array([p in all_split_pids for p in self.pids])
        n_before = len(self.pids)
        self.X = self.X[in_split]
        self.y = self.y[in_split]
        self.pids = self.pids[in_split]
        self.df = self.df.loc[in_split]
        self.allen_aids = self.allen_aids[in_split]
        self.xyz_m = self.xyz_m[in_split]
        print(f"Filtered to {len(self.pids)} channels from {n_before} "
              f"({len(set(self.pids))} PIDs in split)")

        # filter small classes: require >= 3 unique training PIDs per class
        trainval_set = set(trainval_pids)
        unique_classes = np.unique(self.y)
        pid_counts = np.zeros_like(unique_classes)
        for i, c in enumerate(unique_classes):
            train_pids_for_class = set(
                p for p in self.pids[self.y == c] if p in trainval_set
            )
            pid_counts[i] = len(train_pids_for_class)

        min_pids = 3
        keep_classes = unique_classes[pid_counts >= min_pids]
        print(f"Keeping {len(keep_classes)} classes with >= {min_pids} training PIDs")

        # update mapping to only include kept classes
        id_name = self.mapping + "_id"
        id_acronym = self.mapping + "_acronym"
        mapping = self.ba.regions._mapping_from_regions_list(self.labels[keep_classes])
        self.ba.regions.mappings[self.mapping] = mapping

        # re-remap all labels through the updated mapping
        self.df[id_name] = self.ba.regions.remap(self.allen_aids, "Allen", self.mapping)
        self.df[id_acronym] = self.ba.regions.id2acronym(
            self.df[id_name], mapping=self.mapping
        )
        self.labels, self.y = np.unique(
            self.df[id_name].values, return_inverse=True
        )
        self.n_classes = len(self.labels)

        # Build aggregation matrix for hierarchical loss
        self.agg_matrix = None
        if self.hierarchy_weight > 0 and self.mapping != self.coarse_mapping:
            from spike_ephys.classifier.mask_xgboost import MaskedXGBClassifier
            hmap = MaskedXGBClassifier.auto_hierarchy_map(
                list(self.labels), target_mapping=self.coarse_mapping
            )
            agg, fine_to_coarse = MaskedXGBClassifier._build_hierarchy_mapping(
                MaskedXGBClassifier(hierarchy_weight=0),
                list(self.labels), hierarchy_map=hmap
            )
            self.agg_matrix = agg  # (n_fine, n_coarse)
            self.fine_to_coarse = fine_to_coarse  # (n_fine,)
            print(f"Hierarchical loss: {self.n_classes} fine -> "
                  f"{agg.shape[1]} coarse ({self.coarse_mapping}), "
                  f"weight={self.hierarchy_weight}")

        # build fold index
        train_set = set(train_pids)
        val_set = set(val_pids)
        test_set = set(test_pids)

        if self.tune_hyperparams:
            # fold 0 = test, fold 1 = val, fold 2 = train
            ifold = np.full(len(self.pids), -1, dtype=int)
            for i, p in enumerate(self.pids):
                if p in test_set:
                    ifold[i] = 0
                elif p in val_set:
                    ifold[i] = 1
                else:
                    ifold[i] = 2
            self.ifold = ifold
            self.n_folds = 1  # still a single evaluation fold (test)

            n_train = np.sum(self.ifold == 2)
            n_val = np.sum(self.ifold == 1)
            n_test = np.sum(self.ifold == 0)
            print(f"Preset split: {n_train} train, {n_val} val, "
                  f"{n_test} test channels")
        else:
            # fold 0 = test, fold 1 = val, fold 2 = train
            ifold = np.full(len(self.pids), -1, dtype=int)
            for i, p in enumerate(self.pids):
                if p in test_set:
                    ifold[i] = 0
                elif p in val_set:
                    ifold[i] = 1
                else:
                    ifold[i] = 2
            self.ifold = ifold
            self.n_folds = 1

            n_train = np.sum(self.ifold == 2)
            n_val = np.sum(self.ifold == 1)
            n_test = np.sum(self.ifold == 0)
            print(f"Preset split: {n_train} train, {n_val} val, "
                  f"{n_test} test channels")

    def _drop_non_brain_classes(self) -> None:
        """Remove void_fluid channels when training with soft labels."""
        drop_acros = {"void_fluid"}
        acro_col = self.mapping + "_acronym"
        id_col = self.mapping + "_id"
        keep = ~self.df[acro_col].isin(drop_acros)
        # Stash full pre-drop test data so the transformer can use the full
        # probe (void_fluid inclusive) at test time. RoPE positional embeddings
        # then cover every physical channel, and predictions are produced for
        # the dropped channels too (saved separately to disk).
        test_mask = self.ifold == 0
        self._test_full = {
            "X": self.X[test_mask].copy(),
            "pids": np.asarray(self.pids)[test_mask].copy(),
            "chans": np.asarray(self.df.index.get_level_values(1))[test_mask].copy(),
            "df_index": self.df.index[test_mask],
            "acros": self.df[acro_col].values[test_mask].copy(),
        }
        n_before = len(self.pids)
        self.X = self.X[keep.values]
        self.y = self.y[keep.values]
        self.pids = self.pids[keep.values]
        self.allen_aids = self.allen_aids[keep.values]
        self.xyz_m = self.xyz_m[keep.values]
        self.ifold = self.ifold[keep.values]
        self.df = self.df.loc[keep]
        # Recompute labels and y
        self.labels, self.y = np.unique(
            self.df[id_col].values, return_inverse=True
        )
        self.n_classes = len(self.labels)
        print(f"Dropped {drop_acros}: {n_before} -> {len(self.pids)} channels, "
              f"{self.n_classes} classes")

    def _brain_only_label_idx(self, exclude_acros=("void", "void_fluid", "root")):
        """Return (excluded_class_idx, kept_label_idx) for non-brain masking.
        Used to compute macro-F1 over brain regions only during Optuna tuning.
        Default excludes {void, void_fluid, root} -> 10 Cosmos brain regions.
        """
        id_col = self.mapping + "_id"
        acro_col = self.mapping + "_acronym"
        excl = set(exclude_acros)
        excluded = []
        for j, c_id in enumerate(self.labels):
            rows = self.df.loc[self.df[id_col] == c_id, acro_col]
            if len(rows) and rows.iloc[0] in excl:
                excluded.append(j)
        kept = [c for c in range(self.n_classes) if c not in excluded]
        return np.asarray(excluded, dtype=np.int64), kept

    def fit(self, visualize: bool = True, save_results: bool = True) -> None:
        """
        Fit the model to the data with cross-validation.
        When tune_hyperparams is enabled (preset split only), tunes on
        train/val, then retrains on train+val and evaluates on test.
        """
        self.df_predictions = pd.DataFrame(
            index=self.df.index, columns=list(self.labels)
        )

        if self.tune_hyperparams and self.use_preset_split:
            # Preset split with Optuna tuning:
            # fold 2 = train, fold 1 = val, fold 0 = test
            train_idx = self.ifold == 2
            val_idx = self.ifold == 1
            test_idx = self.ifold == 0

            X_train, y_train = self.X[train_idx], self.y[train_idx]
            X_val, y_val = self.X[val_idx], self.y[val_idx]
            X_test, y_test = self.X[test_idx], self.y[test_idx]

            if self.add_synthetic_data:
                X_train, y_train = self._generate_synthetic_training_data(
                    X_train, y_train, self.df.iloc[train_idx], fold_idx=0
                )

            if self.laterality_correct and self.laterality_copy:
                X_train, y_train = self._augment_laterality(X_train, y_train)

            X_train, y_train, sample_weights = self._apply_resampling(
                X_train, y_train
            )

            # Retrain on train+val with best params, evaluate on test
            trainval_idx = (self.ifold == 2) | (self.ifold == 1)
            X_trainval, y_trainval = self.X[trainval_idx], self.y[trainval_idx]

            if self.add_synthetic_data:
                X_trainval, y_trainval = self._generate_synthetic_training_data(
                    X_trainval, y_trainval,
                    self.df.iloc[trainval_idx], fold_idx=0
                )

            if self.laterality_correct and self.laterality_copy:
                X_trainval, y_trainval = self._augment_laterality(
                    X_trainval, y_trainval
                )

            X_trainval, y_trainval, sw_trainval = self._apply_resampling(
                X_trainval, y_trainval
            )

            if self.model_type == "transformer":
                # Tune transformer hyperparameters on train/val
                pids_train = self.pids[train_idx]
                pids_val = self.pids[val_idx]
                pids_test = self.pids[test_idx]
                chans_all = np.asarray(self.df.index.get_level_values(1))
                chans_train = chans_all[train_idx]
                chans_val = chans_all[val_idx]
                chans_test = chans_all[test_idx]
                need_xyz = self.use_soft_labels or self.merfish_weight > 0 or self.merfish_only
                xyz_train_m = self.xyz_m[train_idx] if need_xyz else None
                xyz_val_m = self.xyz_m[val_idx] if need_xyz else None
                xyz_trainval_m = self.xyz_m[trainval_idx] if need_xyz else None

                print("Tuning Transformer hyperparameters with Optuna...")
                best_txf_params = self._optuna_tune_transformer(
                    X_train, y_train, X_val, y_val,
                    pids_train, pids_val,
                    chans_train=chans_train, chans_val=chans_val,
                    xyz_train_m=xyz_train_m, xyz_val_m=xyz_val_m,
                )
                # Apply best params and retrain on train with val for early stopping
                self.d_model = best_txf_params["d_model"]
                self.n_heads = best_txf_params["n_heads"]
                self.n_transformer_layers = best_txf_params["n_transformer_layers"]
                self.dropout = best_txf_params["dropout"]
                self.nn_lr = best_txf_params["nn_lr"]
                self.nn_weight_decay = best_txf_params["nn_weight_decay"]
                self.probe_batch_size = best_txf_params["probe_batch_size"]
                if "merfish_weight" in best_txf_params:
                    self.merfish_weight = best_txf_params["merfish_weight"]
                print("Retraining Transformer on train (val for early stopping)...")
                y_prob = self._fit_fold_transformer(
                    X_train, y_train, X_test,
                    pids_train, pids_test,
                    X_val=X_val, y_val=y_val, pids_val=pids_val,
                    chans_train=chans_train, chans_test=chans_test, chans_val=chans_val,
                    xyz_train_m=xyz_train_m, xyz_val_m=xyz_val_m,
                )
            elif self.model_type == "nn":
                # Tune NN hyperparameters on train/val
                print("Tuning NN hyperparameters with Optuna...")
                best_nn_params = self._optuna_tune_nn(
                    X_train, y_train, X_val, y_val, sample_weights
                )
                # Apply best params and retrain on train+val
                # Use fixed epoch count from tuning (no early stopping needed)
                self.hidden_dims = best_nn_params["hidden_dims"]
                self.dropout = best_nn_params["dropout"]
                self.nn_lr = best_nn_params["nn_lr"]
                self.nn_weight_decay = best_nn_params["nn_weight_decay"]
                self.nn_batch_size = best_nn_params["nn_batch_size"]
                best_epoch = best_nn_params["best_epoch"]
                print(f"Retraining NN on train+val for {best_epoch} epochs...")
                saved_epochs = self.nn_epochs
                saved_patience = self.nn_patience
                self.nn_epochs = best_epoch
                self.nn_patience = best_epoch + 1  # disable early stopping
                y_prob = self._fit_fold_nn(
                    X_trainval, y_trainval, X_test, sw_trainval,
                )
                self.nn_epochs = saved_epochs
                self.nn_patience = saved_patience
            else:
                # Tune XGBoost hyperparameters on train/val
                print("Tuning XGBoost hyperparameters with Optuna...")
                best_params = self._optuna_tune(
                    X_train, y_train, X_val, y_val, sample_weights
                )
                print("Retraining XGBoost on train+val with best params...")
                self.model = XGBClassifier(**best_params, random_state=self.seed)
                self.model.fit(X_trainval, y_trainval, sample_weight=sw_trainval)
                y_prob = self.model.predict_proba(X_test)
            y_pred = np.argmax(y_prob, axis=1)
            print(
                f"  Test bal_acc={balanced_accuracy_score(y_test, y_pred):.3f}  "
                f"f1={f1_score(y_test, y_pred, average='macro'):.3f}"
            )
            self.df_predictions.loc[test_idx, self.labels] = y_prob

        else:
            # Standard path (with preset split: train on fold 2, val on fold 1, test on fold 0)
            for i in range(self.n_folds):
                print(f"Fold {i+1}/{self.n_folds}")
                if self.use_preset_split:
                    train_idx = self.ifold == 2
                    val_idx = self.ifold == 1
                    test_idx = self.ifold == 0
                else:
                    train_idx = self.ifold != i
                    val_idx = None
                    test_idx = self.ifold == i

                if self.model_type == "transformer":
                    # Transformer operates on probe-level sequences
                    X_train, y_train = self.X[train_idx], self.y[train_idx]
                    X_test, y_test = self.X[test_idx], self.y[test_idx]
                    pids_train = self.pids[train_idx]
                    pids_test = self.pids[test_idx]
                    chans_all = np.asarray(self.df.index.get_level_values(1))
                    chans_train = chans_all[train_idx]
                    chans_test = chans_all[test_idx]
                    if val_idx is not None:
                        X_val, y_val = self.X[val_idx], self.y[val_idx]
                        pids_val = self.pids[val_idx]
                        chans_val = chans_all[val_idx]
                    else:
                        X_val, y_val, pids_val = None, None, None
                        chans_val = None

                    # Generate synthetic data if requested
                    X_synth, y_synth = None, None
                    if self.add_synthetic_data:
                        X_all, y_all = self._generate_synthetic_training_data(
                            X_train, y_train, self.df.iloc[train_idx], fold_idx=i
                        )
                        # Synthetic data is appended after original train
                        n_orig = len(X_train)
                        X_synth = X_all[n_orig:]
                        y_synth = y_all[n_orig:]

                    need_xyz = self.use_soft_labels or self.merfish_weight > 0 or self.merfish_only
                    xyz_train_m = self.xyz_m[train_idx] if need_xyz else None
                    xyz_val_m = self.xyz_m[val_idx] if (need_xyz and val_idx is not None) else None

                    y_prob = self._fit_fold_transformer(
                        X_train, y_train, X_test,
                        pids_train, pids_test,
                        X_val=X_val, y_val=y_val, pids_val=pids_val,
                        chans_train=chans_train, chans_test=chans_test, chans_val=chans_val,
                        X_synth=X_synth, y_synth=y_synth,
                        xyz_train_m=xyz_train_m, xyz_val_m=xyz_val_m,
                    )
                else:
                    X_train, y_train = self.X[train_idx], self.y[train_idx]
                    X_test, y_test = self.X[test_idx], self.y[test_idx]
                    if val_idx is not None:
                        X_val, y_val = self.X[val_idx], self.y[val_idx]
                    else:
                        X_val, y_val = None, None

                    if self.add_synthetic_data:
                        X_train, y_train = self._generate_synthetic_training_data(
                            X_train, y_train, self.df.iloc[train_idx], fold_idx=i
                        )

                    if self.laterality_correct and self.laterality_copy:
                        X_train, y_train = self._augment_laterality(X_train, y_train)

                    X_train, y_train, sample_weights = self._apply_resampling(
                        X_train, y_train
                    )

                    y_prob = self.fit_fold(X_train, y_train, X_test, sample_weights,
                                           X_val=X_val, y_val=y_val)

                y_pred = np.argmax(y_prob, axis=1)
                print(
                    f"  bal_acc={balanced_accuracy_score(y_test, y_pred):.3f}  "
                    f"f1={f1_score(y_test, y_pred, average='macro'):.3f}"
                )

                # Evaluate against atlas soft-label ground truth
                if self.use_soft_labels:
                    from iblatlas.atlas import AllenAtlas
                    from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels
                    _ba_eval = AllenAtlas(25)
                    self._register_mapping(_ba_eval)
                    id_col = self.mapping + "_id"
                    acro_col = self.mapping + "_acronym"
                    label2idx_eval = {}
                    for j, c_id in enumerate(self.labels):
                        acro = self.df.loc[self.df[id_col] == c_id, acro_col].iloc[0]
                        label2idx_eval[acro] = j
                    xyz_test_m = self.xyz_m[test_idx]
                    soft_test = bregma_to_soft_labels(
                        xyz_test_m * 1000.0, label2idx_eval, _ba_eval,
                        mapping=self.mapping,
                    )
                    y_soft_gt = np.argmax(soft_test, axis=1)
                    print(
                        f"  (vs soft GT) bal_acc={balanced_accuracy_score(y_soft_gt, y_pred):.3f}  "
                        f"f1={f1_score(y_soft_gt, y_pred, average='macro'):.3f}"
                    )

                self.df_predictions.loc[test_idx, self.labels] = y_prob

        if visualize:
            if self.use_preset_split:
                test_mask = self.ifold == 0
                self.plot_confusion_matrix(
                    self.y[test_mask],
                    self.df_predictions.values[test_mask],
                )
                # Plot confusion matrix against soft GT
                if self.use_soft_labels:
                    from iblatlas.atlas import AllenAtlas
                    from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels
                    _ba_cm = AllenAtlas(25)
                    self._register_mapping(_ba_cm)
                    id_col = self.mapping + "_id"
                    acro_col = self.mapping + "_acronym"
                    label2idx_cm = {}
                    for j, c_id in enumerate(self.labels):
                        acro = self.df.loc[self.df[id_col] == c_id, acro_col].iloc[0]
                        label2idx_cm[acro] = j
                    xyz_test_m = self.xyz_m[test_mask]
                    soft_test = bregma_to_soft_labels(
                        xyz_test_m * 1000.0, label2idx_cm, _ba_cm,
                        mapping=self.mapping,
                    )
                    y_soft_gt = np.argmax(soft_test, axis=1)
                    self.plot_confusion_matrix(
                        y_soft_gt,
                        self.df_predictions.values[test_mask],
                        suffix="soft_GT",
                    )
            else:
                self.plot_confusion_matrix(self.y, self.df_predictions.values)

        if save_results:
            self.save()

    def _generate_synthetic_training_data(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        df_train: pd.DataFrame,
        fold_idx: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate synthetic data and augment training set"""
        print("Generating synthetic data...")
        synth_generator = SyntheticDataGenerator(normalize_agea="train")
        assert len(self.df) == self.X.shape[0]
        synth_generator.train(df_train, self.x_list_synth)
        synth_target, synth_features, synth_loc = (
            synth_generator.generate_synthetic_data(n_probes=self.n_synthetic_probes)
        )
        synth_features = synth_features.reshape(-1, len(self.x_list_synth))

        # filter NaN rows
        valid_idx = ~np.isnan(synth_features).any(axis=1)
        synth_features = synth_features[valid_idx]
        synth_target = synth_target.reshape(-1, 3)[valid_idx]
        synth_loc = synth_loc.reshape(-1, 3)[valid_idx]

        print(f"Adding {self.n_synthetic_probes} synthetic probes to training data...")

        # convert synthetic locations to region labels
        synth_labels = self.ba.get_labels(synth_loc, mode="clip")
        synth_remapped_labels = self.ba.regions.remap(
            synth_labels, "Allen", self.mapping
        )
        synth_y = np.array(
            [
                np.where(self.labels == lab)[0][0]
                for lab in synth_remapped_labels
                if lab in self.labels
            ]
        )

        # reassemble full feature matrix with target coords
        synth_features_full = np.zeros((synth_features.shape[0], self.X.shape[1]))
        synth_features_full[:, self.synth_feature_indices] = synth_target
        feat_idx = [
            i for i in range(self.X.shape[1]) if i not in self.synth_feature_indices
        ]
        synth_features_full[:, feat_idx] = synth_features

        # plot feature distributions
        self._plot_synthetic_distributions(
            X_train, synth_features_full, feat_idx, synth_y, y_train, fold_idx
        )

        X_train = np.vstack([X_train, synth_features_full])
        y_train = np.hstack([y_train, synth_y])
        return X_train, y_train

    def _plot_synthetic_distributions(
        self,
        X_train: np.ndarray,
        synth_features_full: np.ndarray,
        feat_idx: list,
        synth_y: np.ndarray,
        y_train: np.ndarray,
        fold_idx: int,
    ) -> None:
        """Plot feature and label distributions for synthetic vs real data"""
        fig, axs = plt.subplots(10, 2, figsize=(10, 15))
        for j, feat in enumerate(self.x_list_synth):
            if j >= 10:
                break
            bins = np.histogram_bin_edges(
                synth_features_full[:, feat_idx[j]], bins=50
            )
            axs[j, 0].hist(X_train[:, feat_idx[j]], bins=bins)
            axs[j, 0].set_title(f"Training data feature: {feat}")
            axs[j, 1].hist(synth_features_full[:, feat_idx[j]], bins=bins)
            axs[j, 1].set_title(f"Synthetic data feature: {feat}")
        plt.tight_layout()
        plt.savefig(
            self.save_dir
            / f"feature_distribution_fold{fold_idx+1}_n_synthetic_probes_{self.n_synthetic_probes}.png"
        )

        fig, ax = plt.subplots(1, 2, figsize=(10, 5))
        unique, counts = np.unique(y_train, return_counts=True)
        ax[0].bar(unique, counts)
        ax[0].set_title("Training data label distribution")
        ax[0].set_xticks(np.arange(len(self.labels)))
        ax[0].set_xticklabels(
            self.ba.regions.id2acronym(self.labels[unique], mapping=self.mapping),
            rotation=90,
        )
        unique, counts = np.unique(synth_y, return_counts=True)
        ax[1].bar(unique, counts)
        ax[1].set_title("Synthetic data label distribution")
        ax[1].set_xticks(np.arange(len(self.labels)))
        ax[1].set_xticklabels(
            self.ba.regions.id2acronym(self.labels[unique], mapping=self.mapping),
            rotation=90,
        )
        plt.tight_layout()
        plt.savefig(
            self.save_dir
            / f"label_distribution_fold{fold_idx+1}_n_synthetic_probes_{self.n_synthetic_probes}.png"
        )

    def _augment_laterality(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Augment training data by flipping x_target sign"""
        X_train_flipped = X_train.copy()
        X_train_flipped[:, self.x_target_idx] = -X_train_flipped[
            :, self.x_target_idx
        ]
        X_train = np.vstack([X_train, X_train_flipped])
        y_train = np.hstack([y_train, y_train])
        return X_train, y_train

    def _apply_resampling(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """Apply oversampling or reweighting"""
        if self.oversample:
            resample = RandomOverSampler(random_state=self.seed)
            resample_idx, _ = resample.fit_resample(
                np.arange(len(y_train)).reshape(-1, 1), y_train
            )
            resample_idx = resample_idx.ravel()
            return X_train[resample_idx, :], y_train[resample_idx], None
        elif self.reweight:
            sample_weights = compute_sample_weight(
                class_weight="balanced", y=y_train
            )
            return X_train, y_train, sample_weights
        return X_train, y_train, None

    def _optuna_tune(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Tune XGBoost hyperparameters using Optuna with a train/val split.
        Returns the best hyperparameter dict.
        """
        excluded_class_idx_arr, kept_labels = self._brain_only_label_idx()
        print(f"  Optuna F1 excludes ['void','void_fluid','root'] -> class idx "
              f"{excluded_class_idx_arr.tolist()} (kept {len(kept_labels)}/{self.n_classes})")

        def objective(trial):
            params = {
                "max_depth": trial.suggest_int("max_depth", 3, 12),
                "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.5, log=True),
                "subsample": trial.suggest_float("subsample", 0.3, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.3, 1.0),
                "n_estimators": trial.suggest_int("n_estimators", 50, 1500),
            }
            model = XGBClassifier(**params, random_state=self.seed)
            model.fit(X_train, y_train, sample_weight=sample_weights)
            y_pred = model.predict(X_val)
            if len(excluded_class_idx_arr):
                keep = ~np.isin(y_val, excluded_class_idx_arr)
                return f1_score(y_val[keep], y_pred[keep],
                                labels=kept_labels, average='macro', zero_division=0)
            return f1_score(y_val, y_pred, average='macro')

        storage_path = self.save_dir / "optuna_study.db"
        storage = f"sqlite:///{storage_path}"
        study = optuna.create_study(
            study_name="xgb_hparam_tuning",
            storage=storage,
            direction="maximize",
            load_if_exists=True,
        )
        study.optimize(objective, n_trials=self.n_optuna_trials, show_progress_bar=True)

        print(f"  Best trial: macro_f1={study.best_value:.4f}")
        print(f"  Best params: {study.best_params}")
        self.optuna_study = study
        return study.best_params

    def _optuna_tune_nn(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Tune NN hyperparameters using Optuna with a train/val split.
        Returns the best hyperparameter dict.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standardize using training set
        feat_mean = X_train.mean(axis=0)
        feat_std = X_train.std(axis=0)
        feat_std[feat_std == 0] = 1.0
        X_tr = (X_train - feat_mean) / feat_std
        X_v = (X_val - feat_mean) / feat_std

        X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
        y_tr_t = torch.tensor(y_train, dtype=torch.long).to(device)
        X_v_t = torch.tensor(X_v, dtype=torch.float32).to(device)
        y_v_t = torch.tensor(y_val, dtype=torch.long).to(device)

        n_features = X_train.shape[1]

        # Class weights
        if sample_weights is not None:
            class_w = np.zeros(self.n_classes)
            for c in range(self.n_classes):
                mask = y_train == c
                if mask.sum() > 0:
                    class_w[c] = sample_weights[mask].mean()
            class_w_t = torch.tensor(class_w, dtype=torch.float32).to(device)
        elif self.reweight:
            counts = np.bincount(y_train, minlength=self.n_classes).astype(np.float32)
            counts[counts == 0] = 1.0
            class_w_t = torch.tensor(
                len(y_train) / (self.n_classes * counts), dtype=torch.float32
            ).to(device)
        else:
            class_w_t = None

        excluded_class_idx_arr, kept_labels = self._brain_only_label_idx()
        print(f"  Optuna F1 excludes ['void','void_fluid','root'] -> class idx "
              f"{excluded_class_idx_arr.tolist()} (kept {len(kept_labels)}/{self.n_classes})")

        def objective(trial):
            n_layers = trial.suggest_int("n_layers", 1, 4)
            hidden_dims = []
            for i in range(n_layers):
                dim = trial.suggest_categorical(
                    f"hidden_dim_{i}", [64, 128, 256, 512]
                )
                hidden_dims.append(dim)

            dropout = trial.suggest_float("dropout", 0.1, 0.5)
            lr = trial.suggest_float("lr", 1e-4, 1e-2, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
            batch_size = trial.suggest_categorical("batch_size", [256, 512, 1024])

            model = ChannelClassifier(
                n_features=n_features,
                n_classes=self.n_classes,
                hidden_dims=tuple(hidden_dims),
                dropout=dropout,
            ).to(device)

            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
            criterion = nn.CrossEntropyLoss(weight=class_w_t)

            best_val_loss = float("inf")
            best_epoch = 0
            patience_counter = 0
            for epoch in range(self.nn_epochs):
                model.train()
                perm = torch.randperm(len(X_tr_t), device=device)
                for i in range(0, len(X_tr_t), batch_size):
                    idx = perm[i:i + batch_size]
                    loss = criterion(model(X_tr_t[idx]), y_tr_t[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                model.eval()
                with torch.no_grad():
                    val_loss = criterion(model(X_v_t), y_v_t).item()

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_epoch = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.nn_patience:
                        break

                trial.report(val_loss, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Store best epoch count for retrain
            trial.set_user_attr("best_epoch", best_epoch)

            # Evaluate with macro-F1 over brain regions only (excludes void/root).
            model.eval()
            with torch.no_grad():
                val_preds = model(X_v_t).argmax(dim=1).cpu().numpy()
            if len(excluded_class_idx_arr):
                keep = ~np.isin(y_val, excluded_class_idx_arr)
                return f1_score(y_val[keep], val_preds[keep],
                                labels=kept_labels, average='macro', zero_division=0)
            return f1_score(y_val, val_preds, average='macro')

        storage_path = self.save_dir / "optuna_study.db"
        storage = f"sqlite:///{storage_path}"
        study = optuna.create_study(
            study_name="nn_hparam_tuning",
            storage=storage,
            direction="maximize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=10),
        )
        study.optimize(objective, n_trials=self.n_optuna_trials, show_progress_bar=True)

        print(f"  Best trial: macro_f1={study.best_value:.4f}")
        print(f"  Best params: {study.best_params}")
        self.optuna_study = study

        # Extract best params into usable format
        bp = study.best_params
        best_trial = study.best_trial
        best_hidden = [bp[f"hidden_dim_{i}"] for i in range(bp["n_layers"])]
        best_nn_params = {
            "hidden_dims": best_hidden,
            "dropout": bp["dropout"],
            "nn_lr": bp["lr"],
            "nn_weight_decay": bp["weight_decay"],
            "nn_batch_size": bp["batch_size"],
            "best_epoch": best_trial.user_attrs.get("best_epoch", self.nn_epochs),
        }
        return best_nn_params

    def _optuna_tune_transformer(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        pids_train: np.ndarray,
        pids_val: np.ndarray,
        chans_train: np.ndarray = None,
        chans_val: np.ndarray = None,
        xyz_train_m: np.ndarray = None,
        xyz_val_m: np.ndarray = None,
    ) -> dict:
        """Tune ProbeTransformer hyperparameters using Optuna. Optimizes macro F1 on val."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standardize
        feat_mean = X_train.mean(axis=0)
        feat_std = X_train.std(axis=0)
        feat_std[feat_std == 0] = 1.0
        X_tr_s = (X_train - feat_mean) / feat_std
        X_v_s = (X_val - feat_mean) / feat_std

        # Probe geometry for positions, taken from the data rather than a geometry file living on
        # one particular cluster. `.first()` assumes axial_um is the same for a given channel
        # index on every probe -- true for uniform NP1 geometry (probe_geom="NP1"). Inference
        # (ephysatlas.models.probe_transformer) uses each row's own axial_um, which is identical
        # under that assumption; to train on mixed geometries, replace the depths_t[chans_i]
        # lookups below with a per-row depth array.
        # geom = np.load(Path("/projects/bdeu/hyu12/data/ephys-atlas/NP1_geom.npy"))
        # channel_depths = geom[:, 1]
        channel_depths = self.df["axial_um"].groupby(level=1).first().to_numpy()

        # Group into probes
        train_probes = self._group_by_probe(X_tr_s, y_train, pids_train)
        val_probes = self._group_by_probe(X_v_s, y_val, pids_val)

        # Soft labels for train probes (val keeps hard labels for F1 metric).
        soft_by_pid = {}
        if self.use_soft_labels and xyz_train_m is not None:
            from iblatlas.atlas import AllenAtlas
            from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels
            _ba = AllenAtlas(25)
            self._register_mapping(_ba)
            id_col = self.mapping + "_id"
            acro_col = self.mapping + "_acronym"
            label2idx_soft = {}
            for j, c_id in enumerate(self.labels):
                acro = self.df.loc[self.df[id_col] == c_id, acro_col].iloc[0]
                label2idx_soft[acro] = j
            soft_train = bregma_to_soft_labels(
                xyz_train_m * 1000.0, label2idx_soft, _ba, mapping=self.mapping,
            )
            for pid in np.unique(pids_train):
                soft_by_pid[pid] = soft_train[pids_train == pid]

        # MERFISH targets for merfish_only or combined (CE+KL) mode.
        # Combined mode is triggered when merfish_weight>0 and not merfish_only;
        # in that case merfish_weight itself is tuned by Optuna.
        n_merfish_optuna = 0
        merfish_train_by_pid = merfish_val_by_pid = None
        use_merfish = (self.merfish_only or self.merfish_weight > 0) \
            and xyz_train_m is not None and xyz_val_m is not None
        if use_merfish:
            from iblatlas.atlas import AllenAtlas
            from scipy.ndimage import gaussian_filter, map_coordinates
            _path_mf = AllenAtlas._get_cache_dir().joinpath("merfish")
            _mv = np.load(_path_mf.joinpath(f"merfish_{self.merfish_level}.npy"))
            _mv = _mv[:-5]
            _mv = np.nan_to_num(_mv.astype(np.float32), nan=0.0)
            _mv = np.stack([gaussian_filter(_mv[c], sigma=0.5) for c in range(_mv.shape[0])])
            _mv = _mv / (np.sum(_mv, axis=0, keepdims=True) + 1e-10)
            n_brain_ct = _mv.shape[0]
            n_merfish_optuna = n_brain_ct + 1
            _ba_mf = AllenAtlas(25)
            _acro_col = self.mapping + "_acronym"

            def _xyz_to_mf(xyz_m, cosmos_acros):
                ijk = _ba_mf.bc.xyz2i(xyz_m)
                xi, yi, zi = ijk[:, 0], ijk[:, 1], ijk[:, 2]
                co = np.array([xi / 8, zi / 8, yi / 8])
                co[0] = np.clip(co[0], 0, _mv.shape[1] - 1)
                co[1] = np.clip(co[1], 0, _mv.shape[2] - 1)
                co[2] = np.clip(co[2], 0, _mv.shape[3] - 1)
                brain = np.stack([map_coordinates(_mv[c], co, order=1, mode='nearest')
                                  for c in range(n_brain_ct)], axis=-1)
                void_mask = (np.asarray(cosmos_acros) == 'void')
                out = np.zeros((len(brain), n_merfish_optuna), dtype=np.float32)
                out[~void_mask, :n_brain_ct] = brain[~void_mask]
                out[void_mask, -1] = 1.0
                return out

            cosmos_train_o = self.df.loc[self.ifold == 2, _acro_col].values
            cosmos_val_o = self.df.loc[self.ifold == 1, _acro_col].values
            mf_train_all = _xyz_to_mf(xyz_train_m, cosmos_train_o)
            mf_val_all = _xyz_to_mf(xyz_val_m, cosmos_val_o)
            merfish_train_by_pid = {pid: mf_train_all[pids_train == pid]
                                    for pid in np.unique(pids_train)}
            merfish_val_by_pid = {pid: mf_val_all[pids_val == pid]
                                  for pid in np.unique(pids_val)}
            mode = "merfish_only (KL only)" if self.merfish_only else "combined (CE + w*KL, w tuned)"
            metric = "median val KL" if self.merfish_only else "brain-only macro F1"
            print(f"  Optuna mode: {mode}, n_merfish={n_merfish_optuna} "
                  f"= {n_brain_ct} brain + 1 void; metric={metric}")

        # Normalize every probe to (X, y, pid, soft_or_None, mf_or_None).
        # Val never carries soft labels (F1 is computed against hard `y`).
        _mf_tr = merfish_train_by_pid if use_merfish else {}
        _mf_va = merfish_val_by_pid if use_merfish else {}
        train_probes = [(x, y, pid, soft_by_pid.get(pid), _mf_tr.get(pid))
                        for x, y, pid in train_probes]
        val_probes = [(x, y, pid, None, _mf_va.get(pid))
                      for x, y, pid in val_probes]

        n_features = X_train.shape[1]

        # Class weights
        if self.reweight:
            counts = np.bincount(y_train, minlength=self.n_classes).astype(np.float32)
            counts[counts == 0] = 1.0
            class_w = torch.tensor(
                len(y_train) / (self.n_classes * counts), dtype=torch.float32
            ).to(device)
        else:
            class_w = None

        # F1 exclusion: drop void / root from val macro-F1 so tuning targets brain regions.
        if not self.merfish_only:
            excluded_class_idx_arr, kept_labels = self._brain_only_label_idx()
            print(f"  Optuna F1 excludes ['void','void_fluid','root'] -> class idx "
                  f"{excluded_class_idx_arr.tolist()} (kept {len(kept_labels)}/{self.n_classes})")
        else:
            excluded_class_idx_arr, kept_labels = np.array([], dtype=np.int64), []

        depths_t = torch.tensor(channel_depths, dtype=torch.float32).to(device)

        # Build pid -> channel-index tensor for true positional encoding
        # (positions must reflect the physical channel index of each row in X,
        # not its order in the probe-after-filtering).
        chans_by_pid = {}
        if chans_train is not None:
            for pid in np.unique(pids_train):
                chans_by_pid[pid] = torch.tensor(
                    chans_train[pids_train == pid], dtype=torch.long, device=device
                )
        if chans_val is not None:
            for pid in np.unique(pids_val):
                chans_by_pid[pid] = torch.tensor(
                    chans_val[pids_val == pid], dtype=torch.long, device=device
                )

        def _probe_to_tensors(probe_list):
            """Returns (X, y, pos, mask, soft_batch, mf_batch). Probes are 5-tuples
            (X, y, pid, soft_or_None, mf_or_None). soft_batch/mf_batch are None if
            no probe in the list has them."""
            max_len = max(p[0].shape[0] for p in probe_list)
            B = len(probe_list)
            X_batch = torch.zeros(B, max_len, n_features, device=device)
            y_batch = torch.full((B, max_len), -100, dtype=torch.long, device=device)
            pos_batch = torch.zeros(B, max_len, device=device)
            mask_batch = torch.ones(B, max_len, dtype=torch.bool, device=device)
            has_soft = any(p[3] is not None for p in probe_list)
            has_mf = use_merfish and any(p[4] is not None for p in probe_list)
            soft_batch = torch.zeros(B, max_len, self.n_classes, device=device) if has_soft else None
            mf_batch = torch.zeros(B, max_len, n_merfish_optuna, device=device) if has_mf else None
            for i, p in enumerate(probe_list):
                n = p[0].shape[0]
                X_batch[i, :n] = torch.tensor(p[0], dtype=torch.float32)
                y_batch[i, :n] = torch.tensor(p[1], dtype=torch.long)
                chans_i = chans_by_pid.get(p[2])
                if chans_i is not None:
                    pos_batch[i, :n] = depths_t[chans_i[:n]]
                else:
                    pos_batch[i, :n] = depths_t[:n]
                mask_batch[i, :n] = False
                if has_soft and p[3] is not None:
                    soft_batch[i, :n] = torch.tensor(p[3], dtype=torch.float32)
                if has_mf and p[4] is not None:
                    mf_batch[i, :n] = torch.tensor(p[4], dtype=torch.float32)
            return X_batch, y_batch, pos_batch, mask_batch, soft_batch, mf_batch

        def objective(trial):
            d_model = trial.suggest_categorical("d_model", [128, 256])
            valid_heads = [h for h in [2, 4, 8] if d_model % h == 0]
            n_heads = trial.suggest_categorical("n_heads", valid_heads)
            n_layers = trial.suggest_int("n_layers", 3, 6)
            dropout = trial.suggest_float("dropout", 0.1, 0.5)
            lr = trial.suggest_float("lr", 1e-5, 1e-3, log=True)
            weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)
            batch_size = trial.suggest_categorical("probe_batch_size", [4, 8, 16])
            # Tune merfish_weight only in combined mode (CE + w*KL).
            if (not self.merfish_only) and use_merfish:
                mf_weight = trial.suggest_float("merfish_weight", 0.1, 5.0, log=True)
            else:
                mf_weight = 0.0

            model = ProbeTransformer(
                n_features=n_features,
                n_classes=self.n_classes,
                d_model=d_model,
                n_heads=n_heads,
                n_layers=n_layers,
                dropout=dropout,
                n_merfish=n_merfish_optuna,
            ).to(device)

            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
            criterion = nn.CrossEntropyLoss(weight=class_w)

            # Optuna direction is "maximize"; for merfish_only we return -median_KL.
            best_val_metric = -float('inf')
            best_epoch = 0
            patience_counter = 0
            for epoch in range(self.nn_epochs):
                model.train()
                rng = np.random.RandomState(self.seed + epoch)
                perm = rng.permutation(len(train_probes))
                for start in range(0, len(perm), batch_size):
                    batch = [train_probes[j] for j in perm[start:start + batch_size]]
                    X_b, y_b, pos_b, mask_b, soft_b, mf_b = _probe_to_tensors(batch)
                    logits, mf_logits = model(X_b, pos_b, mask_b)
                    y_flat = y_b.reshape(-1)
                    valid = y_flat != -100
                    if self.merfish_only:
                        # KL(target ‖ pred) per channel, mean over channels.
                        mf_pred = F.log_softmax(
                            mf_logits.reshape(-1, n_merfish_optuna)[valid], dim=-1)
                        mf_target = mf_b.reshape(-1, n_merfish_optuna)[valid]
                        loss = F.kl_div(mf_pred, mf_target, reduction='batchmean')
                    else:
                        # CE term: soft if available, else hard.
                        if soft_b is not None:
                            from spike_ephys.classifier.predictor import soft_cross_entropy
                            loss = soft_cross_entropy(
                                logits.reshape(-1, self.n_classes)[valid],
                                soft_b.reshape(-1, self.n_classes)[valid],
                                class_weights=class_w)
                        else:
                            loss = criterion(logits.reshape(-1, self.n_classes), y_flat)
                        # Add MERFISH KL when combined mode.
                        if use_merfish and mf_b is not None:
                            mf_pred = F.log_softmax(
                                mf_logits.reshape(-1, n_merfish_optuna)[valid], dim=-1)
                            mf_target = mf_b.reshape(-1, n_merfish_optuna)[valid]
                            mf_loss = F.kl_div(mf_pred, mf_target, reduction='batchmean')
                            loss = loss + mf_weight * mf_loss
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()

                # Validation
                model.eval()
                with torch.no_grad():
                    X_v, y_v, pos_v, mask_v, _, mf_v = _probe_to_tensors(val_probes)
                    val_logits, val_mf_logits = model(X_v, pos_v, mask_v)
                    valid = y_v.reshape(-1) != -100
                    if self.merfish_only:
                        v_pred = F.softmax(
                            val_mf_logits.reshape(-1, n_merfish_optuna)[valid], dim=-1)
                        v_target = mf_v.reshape(-1, n_merfish_optuna)[valid]
                        # per-channel KL(target ‖ pred), then median.
                        eps = 1e-10
                        per_ch_kl = (v_target * (torch.log(v_target + eps) -
                                                 torch.log(v_pred + eps))).sum(dim=-1)
                        med_kl = per_ch_kl.median().item()
                        val_metric = -med_kl  # higher is better for optuna
                    else:
                        val_preds = val_logits.reshape(-1, self.n_classes)[valid].argmax(dim=1).cpu().numpy()
                        val_true = y_v.reshape(-1)[valid].cpu().numpy()
                        if len(excluded_class_idx_arr):
                            keep = ~np.isin(val_true, excluded_class_idx_arr)
                            val_metric = f1_score(val_true[keep], val_preds[keep],
                                                  labels=kept_labels, average='macro', zero_division=0)
                        else:
                            val_metric = f1_score(val_true, val_preds, average='macro')

                trial.report(val_metric, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

                if val_metric > best_val_metric:
                    best_val_metric = val_metric
                    best_epoch = epoch + 1
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= self.nn_patience:
                        break

            trial.set_user_attr("best_epoch", best_epoch)
            return best_val_metric

        storage_path = self.save_dir / "optuna_study.db"
        storage = f"sqlite:///{storage_path}"
        study = optuna.create_study(
            study_name="transformer_hparam_tuning",
            storage=storage,
            direction="maximize",
            load_if_exists=True,
            pruner=optuna.pruners.MedianPruner(n_warmup_steps=30),
        )
        study.optimize(objective, n_trials=self.n_optuna_trials, show_progress_bar=True)

        if self.merfish_only:
            print(f"  Best trial: median val KL={-study.best_value:.4f}")
        else:
            print(f"  Best trial: macro_f1={study.best_value:.4f}")
        print(f"  Best params: {study.best_params}")
        self.optuna_study = study

        bp = study.best_params
        best_trial = study.best_trial
        out = {
            "d_model": bp["d_model"],
            "n_heads": bp["n_heads"],
            "n_transformer_layers": bp["n_layers"],
            "dropout": bp["dropout"],
            "nn_lr": bp["lr"],
            "nn_weight_decay": bp["weight_decay"],
            "probe_batch_size": bp["probe_batch_size"],
            "best_epoch": best_trial.user_attrs.get("best_epoch", self.nn_epochs),
        }
        if "merfish_weight" in bp:
            out["merfish_weight"] = bp["merfish_weight"]
        return out

    def fit_fold(self, X_train, y_train, X_test, sample_weights: Optional[np.ndarray] = None,
                 X_val: np.ndarray = None, y_val: np.ndarray = None) -> np.ndarray:
        """
        Fit the model to the data with a single fold
        """
        if self.model_type == "nn":
            return self._fit_fold_nn(X_train, y_train, X_test, sample_weights,
                                     X_val=X_val, y_val=y_val)
        self.model = XGBClassifier(**self.xgb_params, random_state=self.seed)
        self.model.fit(X_train, y_train, sample_weight=sample_weights)
        y_prob = self.model.predict_proba(X_test)
        return y_prob

    def _fit_fold_nn(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
    ) -> np.ndarray:
        """Train NN classifier on one fold, return test probabilities."""
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standardize features
        feat_mean = X_train.mean(axis=0)
        feat_std = X_train.std(axis=0)
        feat_std[feat_std == 0] = 1.0
        self.feat_mean = feat_mean
        self.feat_std = feat_std

        X_tr = (X_train - feat_mean) / feat_std
        X_te = (X_test - feat_mean) / feat_std

        n_features = X_train.shape[1]
        # Seed torch/cuda/random so weight init is reproducible per --seed and varies across seeds.
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        random.seed(self.seed)
        model = ChannelClassifier(
            n_features=n_features,
            n_classes=self.n_classes,
            hidden_dims=tuple(self.hidden_dims),
            dropout=self.dropout,
        ).to(device)

        optimizer = torch.optim.Adam(
            model.parameters(), lr=self.nn_lr, weight_decay=self.nn_weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        # Class weights for loss
        if sample_weights is not None:
            # Convert per-sample weights to per-class weights
            class_w = np.zeros(self.n_classes)
            for c in range(self.n_classes):
                mask = y_train == c
                if mask.sum() > 0:
                    class_w[c] = sample_weights[mask].mean()
            class_w = torch.tensor(class_w, dtype=torch.float32).to(device)
        elif self.reweight:
            counts = np.bincount(y_train, minlength=self.n_classes).astype(np.float32)
            counts[counts == 0] = 1.0
            class_w = torch.tensor(len(y_train) / (self.n_classes * counts),
                                   dtype=torch.float32).to(device)
        else:
            class_w = None

        criterion = nn.CrossEntropyLoss(weight=class_w)

        # Hierarchical loss setup
        agg_t = None
        if self.agg_matrix is not None and self.hierarchy_weight > 0:
            agg_t = torch.tensor(self.agg_matrix, dtype=torch.float32).to(device)
            coarse_criterion = nn.CrossEntropyLoss()

        # Validation split: use last 10% of training if no explicit val set
        if X_val is None:
            n_val = max(1, int(0.1 * len(X_tr)))
            perm = np.random.RandomState(self.seed).permutation(len(X_tr))
            val_idx = perm[:n_val]
            tr_idx = perm[n_val:]
            X_v = torch.tensor(X_tr[val_idx], dtype=torch.float32).to(device)
            y_v = torch.tensor(y_train[val_idx], dtype=torch.long).to(device)
            X_tr_t = torch.tensor(X_tr[tr_idx], dtype=torch.float32).to(device)
            y_tr_t = torch.tensor(y_train[tr_idx], dtype=torch.long).to(device)
        else:
            X_v = torch.tensor((X_val - feat_mean) / feat_std, dtype=torch.float32).to(device)
            y_v = torch.tensor(y_val, dtype=torch.long).to(device)
            X_tr_t = torch.tensor(X_tr, dtype=torch.float32).to(device)
            y_tr_t = torch.tensor(y_train, dtype=torch.long).to(device)

        X_te_t = torch.tensor(X_te, dtype=torch.float32).to(device)

        # Training loop
        best_val_bal_acc = -1.0
        best_state = None
        patience_counter = 0
        batch_size = self.nn_batch_size

        for epoch in range(self.nn_epochs):
            model.train()
            perm = torch.randperm(len(X_tr_t), device=device)
            epoch_loss = 0.0
            n_batches = 0
            for i in range(0, len(X_tr_t), batch_size):
                idx = perm[i:i + batch_size]
                logits = model(X_tr_t[idx])
                loss = criterion(logits, y_tr_t[idx])
                if agg_t is not None:
                    coarse_logits = logits @ agg_t
                    coarse_labels = torch.tensor(
                        self.fine_to_coarse[y_tr_t[idx].cpu().numpy()],
                        dtype=torch.long, device=device
                    )
                    loss = loss + self.hierarchy_weight * coarse_criterion(
                        coarse_logits, coarse_labels
                    )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            # Validation
            model.eval()
            with torch.no_grad():
                val_logits = model(X_v)
                val_loss = criterion(val_logits, y_v).item()
                val_preds = val_logits.argmax(dim=1).cpu().numpy()
                val_bal_acc = balanced_accuracy_score(y_v.cpu().numpy(), val_preds)

            scheduler.step(val_loss)

            if epoch % 10 == 0 or epoch == self.nn_epochs - 1:
                print(f"    Epoch {epoch+1:>3d}/{self.nn_epochs}  "
                      f"train_loss={epoch_loss/n_batches:.4f}  "
                      f"val_loss={val_loss:.4f}  val_bal_acc={val_bal_acc:.4f}")

            if val_bal_acc > best_val_bal_acc:
                best_val_bal_acc = val_bal_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.nn_patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

        # Load best model and predict
        model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.device = device

        with torch.no_grad():
            test_logits = model(X_te_t)
            y_prob = torch.softmax(test_logits / self.temperature, dim=-1).cpu().numpy()
        return y_prob

    def _group_by_probe(self, X, y, pids):
        """Group channels into per-probe arrays. Returns list of (X_probe, y_probe, pid)."""
        unique_pids = np.unique(pids)
        probes = []
        for pid in unique_pids:
            mask = pids == pid
            probes.append((X[mask], y[mask], pid))
        return probes

    def _fit_fold_transformer(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        pids_train: np.ndarray,
        pids_test: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        pids_val: np.ndarray = None,
        chans_train: np.ndarray = None,
        chans_test: np.ndarray = None,
        chans_val: np.ndarray = None,
        X_synth: np.ndarray = None,
        y_synth: np.ndarray = None,
        xyz_train_m: np.ndarray = None,
        xyz_val_m: np.ndarray = None,
    ) -> np.ndarray:
        """Train ProbeTransformer on probe-level sequences, return test probabilities.

        Synthetic data (if provided) is chunked into pseudo-probes of 384 channels.
        """
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Standardize using train stats
        feat_mean = X_train.mean(axis=0)
        feat_std = X_train.std(axis=0)
        feat_std[feat_std == 0] = 1.0
        self.feat_mean = feat_mean
        self.feat_std = feat_std

        X_train_s = (X_train - feat_mean) / feat_std
        X_test_s = (X_test - feat_mean) / feat_std

        # Probe geometry for positions, from the data rather than a cluster-local geometry file.
        # See the note in _optuna_tune_transformer on the uniform-NP1-geometry assumption.
        # geom_path = Path("/projects/bdeu/hyu12/data/ephys-atlas/NP1_geom.npy")
        # geom = np.load(geom_path)  # (384, 2): x, y(depth)
        # channel_depths = geom[:, 1]  # depth in µm
        channel_depths = self.df["axial_um"].groupby(level=1).first().to_numpy()

        # Group real data into probes
        train_probes = self._group_by_probe(X_train_s, y_train, pids_train)
        # For test, we need the labels that correspond to X_test
        test_idx_mask = self.ifold == 0 if hasattr(self, 'ifold') else np.ones(len(self.y), dtype=bool)
        y_test = self.y[test_idx_mask][:len(X_test_s)]
        # Build test_probes from full pre-drop data when available (transformer
        # sees void_fluid channels too, so positional embeddings span the full
        # probe). y is filled with the ignore-sentinel since it's unused at
        # inference. Mapping between kept (caller-visible) channels and full
        # probe positions is preserved via (pid, chan) keys below.
        use_full_test = hasattr(self, "_test_full")
        if use_full_test:
            _tf = self._test_full
            X_test_full_s = (_tf["X"] - feat_mean) / feat_std
            y_test_full = np.full(len(X_test_full_s), -100, dtype=np.int64)
            test_probes = self._group_by_probe(
                X_test_full_s, y_test_full, _tf["pids"]
            )
            n_extra = len(X_test_full_s) - len(X_test_s)
            print(f"    Test: using full pre-drop set "
                  f"({len(X_test_full_s)} channels = {len(X_test_s)} kept "
                  f"+ {n_extra} void_fluid)")
        else:
            test_probes = self._group_by_probe(X_test_s, y_test, pids_test)

        # Add synthetic pseudo-probes to training
        if X_synth is not None and len(X_synth) > 0:
            X_synth_s = (X_synth - feat_mean) / feat_std
            chunk_size = 384
            n_synth_probes = 0
            for start in range(0, len(X_synth_s), chunk_size):
                end = min(start + chunk_size, len(X_synth_s))
                train_probes.append((
                    X_synth_s[start:end],
                    y_synth[start:end],
                    f"synth_{n_synth_probes}"
                ))
                n_synth_probes += 1
            print(f"    Added {n_synth_probes} synthetic pseudo-probes")

        if X_val is not None:
            X_val_s = (X_val - feat_mean) / feat_std
            val_probes = self._group_by_probe(X_val_s, y_val, pids_val)
        else:
            # Use 10% of train probes as val
            n_val = max(1, int(0.1 * len(train_probes)))
            rng = np.random.RandomState(self.seed)
            perm = rng.permutation(len(train_probes))
            val_probes = [train_probes[i] for i in perm[:n_val]]
            train_probes = [train_probes[i] for i in perm[n_val:]]

        # Compute atlas soft labels per channel and attach to probes as 4th element
        use_soft = self.use_soft_labels and xyz_train_m is not None
        if use_soft:
            from iblatlas.atlas import AllenAtlas
            from spike_ephys.pt_segmentation.dataset import bregma_to_soft_labels
            _ba = AllenAtlas(25)
            self._register_mapping(_ba)
            id_col = self.mapping + "_id"
            acro_col = self.mapping + "_acronym"
            label2idx_soft = {}
            for j, c_id in enumerate(self.labels):
                acro = self.df.loc[self.df[id_col] == c_id, acro_col].iloc[0]
                label2idx_soft[acro] = j
            # Per-channel soft targets (m → mm)
            soft_train_all = bregma_to_soft_labels(
                xyz_train_m * 1000.0, label2idx_soft, _ba, mapping=self.mapping,
            )
            # Build pid → soft_labels array (aligned with pids_train)
            soft_by_pid = {}
            for pid in np.unique(pids_train):
                mask = pids_train == pid
                soft_by_pid[pid] = soft_train_all[mask]
            # Re-attach soft labels to train_probes (real probes only; synth probes have None)
            train_probes = [
                (x, y, pid, soft_by_pid.get(pid))
                for x, y, pid in train_probes
            ]
            print(f"    Soft labels computed for {len(soft_by_pid)} real train probes")

        # Load MERFISH volumes and compute per-channel cell-type distribution targets
        use_merfish = (self.merfish_weight > 0 or self.merfish_only) and xyz_train_m is not None
        n_merfish = 0
        if use_merfish:
            from iblatlas.atlas import AllenAtlas
            path_merfish = AllenAtlas._get_cache_dir().joinpath("merfish")
            from scipy.ndimage import gaussian_filter, map_coordinates
            merfish_vols = np.load(path_merfish.joinpath(f"merfish_{self.merfish_level}.npy"))
            merfish_vols = merfish_vols[:-5]  # remove non-neuronal classes
            merfish_vols = np.nan_to_num(merfish_vols.astype(np.float32), nan=0.0)
            merfish_vols = np.stack([gaussian_filter(merfish_vols[c], sigma=0.5)
                                     for c in range(merfish_vols.shape[0])])
            merfish_vols = merfish_vols / (np.sum(merfish_vols, axis=0, keepdims=True) + 1e-10)
            # Append a "void" cell type as the (N+1)-th class. Channels in Cosmos void
            # get all probability mass on this slot; non-void channels keep the 29 MERFISH
            # types (with 0 in the void slot). Bumps n_merfish: 29 -> 30.
            n_celltypes_brain = merfish_vols.shape[0]
            n_merfish = n_celltypes_brain + 1
            _ba_mf = AllenAtlas(25)
            _acro_col = self.mapping + "_acronym"
            cosmos_train = self.df.loc[self.ifold == 2, _acro_col].values
            cosmos_val = (self.df.loc[self.ifold == 1, _acro_col].values
                          if (self.ifold == 1).any() else None)

            _merfish_scale = 8  # MERFISH volume is 8× downsampled vs 25µm atlas

            def _xyz_to_merfish(xyz_m, cosmos_acros):
                """Returns (N, n_celltypes_brain+1). Last col = 1.0 if cosmos==void else 0."""
                ijk = _ba_mf.bc.xyz2i(xyz_m)
                xi, yi, zi = ijk[:, 0], ijk[:, 1], ijk[:, 2]
                coords = np.array([xi / _merfish_scale, zi / _merfish_scale, yi / _merfish_scale])
                coords[0] = np.clip(coords[0], 0, merfish_vols.shape[1] - 1)
                coords[1] = np.clip(coords[1], 0, merfish_vols.shape[2] - 1)
                coords[2] = np.clip(coords[2], 0, merfish_vols.shape[3] - 1)
                brain = np.stack(
                    [map_coordinates(merfish_vols[c], coords, order=1, mode='nearest')
                     for c in range(n_celltypes_brain)], axis=-1)
                # void augmentation
                void_mask = (np.asarray(cosmos_acros) == 'void')
                out = np.zeros((len(brain), n_merfish), dtype=np.float32)
                out[~void_mask, :n_celltypes_brain] = brain[~void_mask]
                out[void_mask, -1] = 1.0
                return out

            merfish_train_all = _xyz_to_merfish(xyz_train_m, cosmos_train)
            # Per-cell-type weights: inverse mean probability, normalized to mean=1
            _ct_mean = merfish_train_all.mean(axis=0)  # (30,) including void
            _ct_w = 1.0 / (_ct_mean + 1e-6)
            _ct_w = _ct_w / _ct_w.mean()  # normalize to mean=1
            np.save(self.save_dir / "merfish_ct_weights.npy", _ct_w)
            print(f"    Cell-type weights: min={_ct_w.min():.2f} max={_ct_w.max():.2f}")
            print(f"    MERFISH head: {n_merfish} cell types ({n_celltypes_brain} brain + 1 void)")
            merfish_by_pid = {
                pid: merfish_train_all[pids_train == pid] for pid in np.unique(pids_train)
            }
            # Normalise probe tuples to (X, y, pid, soft_or_None, merfish)
            train_probes = [
                (*p[:3], p[3] if len(p) > 3 else None, merfish_by_pid.get(p[2]))
                for p in train_probes
            ]
            # Also attach MERFISH targets to val probes for merfish_only validation
            if xyz_val_m is not None and pids_val is not None and cosmos_val is not None:
                merfish_val_all = _xyz_to_merfish(xyz_val_m, cosmos_val)
                merfish_val_by_pid = {
                    pid: merfish_val_all[pids_val == pid] for pid in np.unique(pids_val)
                }
                val_probes = [
                    (*p[:3], p[3] if len(p) > 3 else None, merfish_val_by_pid.get(p[2]))
                    for p in val_probes
                ]
            print(f"    MERFISH weight={self.merfish_weight:.2f}, merfish_only={self.merfish_only}")
            # Stash for test-time prediction
            self._xyz_to_merfish_fn = _xyz_to_merfish
            self._n_merfish = n_merfish

        n_features = X_train.shape[1]
        # Seed torch/cuda/random so weight init is reproducible per --seed and varies across seeds.
        torch.manual_seed(self.seed)
        torch.cuda.manual_seed_all(self.seed)
        random.seed(self.seed)
        model = ProbeTransformer(
            n_features=n_features,
            n_classes=self.n_classes,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_transformer_layers,
            dropout=self.dropout,
            n_merfish=n_merfish,
        ).to(device)

        n_params = sum(p.numel() for p in model.parameters())
        print(f"    ProbeTransformer: {n_params:,} params, d_model={self.d_model}, "
              f"heads={self.n_heads}, layers={self.n_transformer_layers}")

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.nn_lr, weight_decay=self.nn_weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=5, factor=0.5
        )

        # Class weights (for CE loss and per-channel MERFISH reweighting)
        counts = np.bincount(y_train, minlength=self.n_classes).astype(np.float32)
        counts[counts == 0] = 1.0
        if self.reweight:
            class_w = torch.tensor(
                len(y_train) / (self.n_classes * counts), dtype=torch.float32
            ).to(device)
        else:
            class_w = None
        # Per-region weights for MERFISH loss: inverse frequency, normalized to mean=1.
        # Disabled (set to ones) when --no_ct_weighting is passed.
        if self.no_ct_weighting:
            merfish_region_w = torch.ones(self.n_classes, dtype=torch.float32, device=device)
        else:
            _region_w = len(y_train) / (self.n_classes * counts)
            _region_w = _region_w / _region_w.mean()
            merfish_region_w = torch.tensor(_region_w, dtype=torch.float32).to(device)
        # Per-cell-type weights for MERFISH KL loss
        if use_merfish:
            if self.no_ct_weighting:
                merfish_ct_w = torch.ones(n_merfish, dtype=torch.float32, device=device)
                print(f"    no_ct_weighting=True -> per-CT and per-region weights disabled")
            else:
                merfish_ct_w = torch.tensor(_ct_w, dtype=torch.float32).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_w)

        # Hierarchical loss setup
        agg_t = None
        if self.agg_matrix is not None and self.hierarchy_weight > 0:
            agg_t = torch.tensor(self.agg_matrix, dtype=torch.float32).to(device)
            coarse_criterion = nn.CrossEntropyLoss()

        # Precompute positions tensor
        depths_t = torch.tensor(channel_depths, dtype=torch.float32).to(device)

        # Build pid -> channel-index tensor (real probes only; synth pids absent
        # so they fall back to depths_t[:L]). For test pids we prefer the full
        # pre-drop channel set when available, so positional embeddings cover
        # every physical channel of the probe.
        chans_by_pid = {}
        if chans_train is not None:
            for pid in np.unique(pids_train):
                chans_by_pid[pid] = torch.tensor(
                    chans_train[pids_train == pid], dtype=torch.long, device=device
                )
        if chans_val is not None and pids_val is not None:
            for pid in np.unique(pids_val):
                chans_by_pid[pid] = torch.tensor(
                    chans_val[pids_val == pid], dtype=torch.long, device=device
                )
        if use_full_test:
            _tf = self._test_full
            for pid in np.unique(_tf["pids"]):
                chans_by_pid[pid] = torch.tensor(
                    _tf["chans"][_tf["pids"] == pid], dtype=torch.long, device=device
                )
        elif chans_test is not None:
            for pid in np.unique(pids_test):
                chans_by_pid[pid] = torch.tensor(
                    chans_test[pids_test == pid], dtype=torch.long, device=device
                )

        def _probe_to_tensors(probe_list):
            """Convert probe list to padded batch tensors.

            probe_list entries: (X, y, pid) or (X, y, pid, soft) or (X, y, pid, soft, merfish).
            Returns soft_batch=None and merfish_batch=None when not present.
            """
            max_len = max(p[0].shape[0] for p in probe_list)
            B = len(probe_list)
            X_batch = torch.zeros(B, max_len, n_features, device=device)
            y_batch = torch.full((B, max_len), -100, dtype=torch.long, device=device)
            pos_batch = torch.zeros(B, max_len, device=device)
            mask_batch = torch.ones(B, max_len, dtype=torch.bool, device=device)
            # Use soft labels only if every probe in the batch has them
            has_soft = all(len(p) > 3 and p[3] is not None for p in probe_list)
            soft_batch = torch.zeros(B, max_len, self.n_classes, device=device) if has_soft else None
            has_merfish = n_merfish > 0 and all(len(p) > 4 and p[4] is not None for p in probe_list)
            merfish_batch = torch.zeros(B, max_len, n_merfish, device=device) if has_merfish else None
            for i, probe in enumerate(probe_list):
                xp, yp = probe[0], probe[1]
                L = xp.shape[0]
                X_batch[i, :L] = torch.tensor(xp, dtype=torch.float32)
                y_batch[i, :L] = torch.tensor(yp, dtype=torch.long)
                chans_i = chans_by_pid.get(probe[2])
                if chans_i is not None:
                    pos_batch[i, :L] = depths_t[chans_i[:L]]
                else:
                    pos_batch[i, :L] = depths_t[:L]
                mask_batch[i, :L] = False
                if has_soft:
                    soft_batch[i, :L] = torch.tensor(probe[3], dtype=torch.float32)
                if has_merfish:
                    merfish_batch[i, :L] = torch.tensor(probe[4], dtype=torch.float32)
            return X_batch, y_batch, pos_batch, mask_batch, soft_batch, merfish_batch

        # Training loop
        best_val_metric = float('inf') if self.merfish_only else -1.0
        best_state = None
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': [], 'val_bal_acc': [],
                    'train_cls': [], 'train_mrf': []}

        for epoch in range(self.nn_epochs):
            model.train()
            rng = np.random.RandomState(self.seed + epoch)
            perm = rng.permutation(len(train_probes))
            epoch_loss = 0.0
            epoch_cls_loss = 0.0
            epoch_mf_loss = 0.0
            n_probes = 0

            # Mini-batch of probes
            probe_batch_size = self.probe_batch_size
            for start in range(0, len(train_probes), probe_batch_size):
                batch_idx = perm[start:start + probe_batch_size]
                batch = [train_probes[i] for i in batch_idx]
                X_b, y_b, pos_b, mask_b, soft_b, merfish_b = _probe_to_tensors(batch)

                logits, merfish_logits = model(X_b, pos_b, mask_b)  # (B, L, C), (B, L, M) or None
                logits_flat = logits.reshape(-1, self.n_classes)
                y_flat = y_b.reshape(-1)
                if self.merfish_only:
                    # MERFISH-only mode: skip region classification loss
                    cls_loss_val = 0.0
                    loss = torch.tensor(0.0, device=device)
                elif soft_b is not None:
                    # Soft CE on valid (non-padded) positions only
                    valid = y_flat != -100
                    loss = soft_cross_entropy(
                        logits_flat[valid], soft_b.reshape(-1, self.n_classes)[valid], class_w
                    )
                    cls_loss_val = loss.item()
                else:
                    loss = criterion(logits_flat, y_flat)
                    cls_loss_val = loss.item()
                mf_loss_val = 0.0
                if merfish_logits is not None and merfish_b is not None:
                    valid_mf = y_flat != -100
                    mf_pred = F.log_softmax(merfish_logits.reshape(-1, n_merfish)[valid_mf], dim=-1)
                    mf_target = merfish_b.reshape(-1, n_merfish)[valid_mf]
                    # Weighted KL: weight per cell type by inverse frequency
                    # KL(p||q) = sum_k w_k * p_k * (log p_k - log q_k)
                    per_ct_kl = mf_target * (torch.log(mf_target + 1e-10) - mf_pred)  # (N, 29)
                    weighted_kl = (per_ct_kl * merfish_ct_w).sum(dim=-1)  # (N,)
                    # Also weight per channel by region frequency
                    mf_w = merfish_region_w[y_flat[valid_mf]]
                    mf_loss = (weighted_kl * mf_w).mean()
                    mf_loss_val = mf_loss.item()
                    loss = loss + self.merfish_weight * mf_loss
                if agg_t is not None:
                    coarse_logits = logits_flat @ agg_t
                    valid = y_flat != -100
                    coarse_labels = torch.zeros_like(y_flat)
                    coarse_labels[valid] = torch.tensor(
                        self.fine_to_coarse[y_flat[valid].cpu().numpy()],
                        dtype=torch.long, device=device
                    )
                    coarse_labels[~valid] = -100
                    loss = loss + self.hierarchy_weight * coarse_criterion(
                        coarse_logits, coarse_labels
                    )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * len(batch)
                epoch_cls_loss += cls_loss_val * len(batch)
                epoch_mf_loss += mf_loss_val * len(batch)
                n_probes += len(batch)

            # Validation
            model.eval()
            with torch.no_grad():
                X_v, y_v, pos_v, mask_v, _, merfish_v = _probe_to_tensors(val_probes)
                val_logits, val_merfish_logits = model(X_v, pos_v, mask_v)
                val_y_flat = y_v.reshape(-1)
                if self.merfish_only and val_merfish_logits is not None and merfish_v is not None:
                    valid_mf_v = val_y_flat != -100
                    val_mf_pred = F.log_softmax(val_merfish_logits.reshape(-1, n_merfish)[valid_mf_v], dim=-1)
                    val_mf_target = merfish_v.reshape(-1, n_merfish)[valid_mf_v]
                    val_loss = F.kl_div(val_mf_pred, val_mf_target, reduction='batchmean').item()
                else:
                    val_loss = criterion(
                        val_logits.reshape(-1, self.n_classes), val_y_flat
                    ).item()
                valid = val_y_flat != -100
                val_preds = val_logits.reshape(-1, self.n_classes)[valid].argmax(dim=1)
                val_bal_acc = balanced_accuracy_score(
                    val_y_flat[valid].cpu().numpy(),
                    val_preds.cpu().numpy()
                )

            scheduler.step(val_loss)
            history['train_loss'].append(epoch_loss / n_probes)
            history['val_loss'].append(val_loss)
            history['val_bal_acc'].append(val_bal_acc)
            history['train_cls'].append(epoch_cls_loss / n_probes)
            history['train_mrf'].append(epoch_mf_loss / n_probes)

            if epoch % 10 == 0 or epoch == self.nn_epochs - 1:
                mf_str = (f"  cls={epoch_cls_loss/n_probes:.4f}"
                          f"  mrf={epoch_mf_loss/n_probes:.4f}") if n_merfish > 0 else ""
                print(f"    Epoch {epoch+1:>3d}/{self.nn_epochs}  "
                      f"train_loss={epoch_loss/n_probes:.4f}{mf_str}  "
                      f"val_loss={val_loss:.4f}  val_bal_acc={val_bal_acc:.4f}")

            # Early stopping: use val_loss in merfish_only mode, val_bal_acc otherwise
            if self.merfish_only:
                improved = val_loss < best_val_metric
            else:
                improved = val_bal_acc > best_val_metric
            if improved:
                best_val_metric = val_loss if self.merfish_only else val_bal_acc
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.nn_patience:
                    print(f"    Early stopping at epoch {epoch+1}")
                    break

        # Save training curves
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        epochs = np.arange(1, len(history['train_loss']) + 1)
        axes[0].plot(epochs, history['train_loss'], label='train')
        axes[0].plot(epochs, history['val_loss'], label='val')
        axes[0].set_xlabel('Epoch'); axes[0].set_ylabel('Loss'); axes[0].legend()
        axes[0].set_title('Total loss')
        if n_merfish > 0:
            axes[1].plot(epochs, history['train_mrf'], label='train mrf')
            axes[1].plot(epochs, history['val_loss'], label='val loss')
            axes[1].set_xlabel('Epoch'); axes[1].set_ylabel('KL div'); axes[1].legend()
            axes[1].set_title('MERFISH KL loss')
        axes[2].plot(epochs, history['val_bal_acc'])
        axes[2].set_xlabel('Epoch'); axes[2].set_ylabel('Balanced acc')
        axes[2].set_title('Val balanced accuracy')
        plt.tight_layout()
        plt.savefig(self.save_dir / 'training_curves.png', dpi=150, bbox_inches='tight')
        plt.close()
        np.savez(self.save_dir / 'training_history.npz', **{k: np.array(v) for k, v in history.items()})
        print(f"    Saved training_curves.png and training_history.npz")

        # Load best model and predict on test
        model.load_state_dict(best_state)
        model.eval()
        self.model = model
        self.device = device

        # Predict per test probe, collect channel-level probabilities (region + MERFISH).
        # When use_full_test is True, test_probes span the full pre-drop probes
        # (void_fluid inclusive); y_prob_all/mf_prob_all are sized accordingly.
        n_test_chan = sum(x.shape[0] for x, _, _ in test_probes)
        y_prob_all = np.zeros((n_test_chan, self.n_classes))
        mf_prob_all = np.zeros((n_test_chan, n_merfish), dtype=np.float32) if n_merfish > 0 else None
        offset = 0
        with torch.no_grad():
            for xp, yp, pid in test_probes:
                L = xp.shape[0]
                X_t = torch.tensor(xp, dtype=torch.float32).unsqueeze(0).to(device)
                chans_i = chans_by_pid.get(pid)
                if chans_i is not None:
                    pos_t = depths_t[chans_i[:L]].unsqueeze(0)
                else:
                    pos_t = depths_t[:L].unsqueeze(0)
                logits, mf_logits = model(X_t, pos_t)  # (1, L, C), (1, L, M) or None
                probs = torch.softmax(logits[0] / self.temperature, dim=-1)
                y_prob_all[offset:offset + L] = probs.cpu().numpy()
                if mf_prob_all is not None and mf_logits is not None:
                    mf_prob_all[offset:offset + L] = torch.softmax(mf_logits[0], dim=-1).cpu().numpy()
                offset += L

        # When predicting on the full pre-drop test set, save predictions for
        # all channels (incl. void_fluid) to disk, then build the kept-channel
        # subset (in pids_test pid-sorted order) for the existing return path
        # and MERFISH save below.
        if use_full_test:
            _tf = self._test_full
            # (pid, chan) -> row index in y_prob_all / mf_prob_all
            full_idx_lookup = {}
            _full_index_tuples = []
            _full_acros_ordered = []
            _off = 0
            _acros_by_pid_chan = {
                (pid, c): a for pid, c, a in zip(_tf["pids"], _tf["chans"], _tf["acros"])
            }
            for pid in np.unique(_tf["pids"]):
                m = _tf["pids"] == pid
                for c in _tf["chans"][m]:
                    full_idx_lookup[(pid, c)] = _off
                    _full_index_tuples.append((pid, c))
                    _full_acros_ordered.append(_acros_by_pid_chan[(pid, c)])
                    _off += 1
            # Save region predictions for the full probe (includes void_fluid).
            full_index = pd.MultiIndex.from_tuples(
                _full_index_tuples, names=_tf["df_index"].names
            )
            df_full = pd.DataFrame(
                y_prob_all, index=full_index, columns=list(self.labels)
            )
            df_full[self.mapping + "_acronym"] = _full_acros_ordered
            df_full.to_parquet(self.save_dir / "transformer_test_predictions_full.pqt")
            print(f"    Saved transformer_test_predictions_full.pqt "
                  f"({len(df_full)} channels incl. void_fluid)")
            # Subset y_prob_all / mf_prob_all to kept channels, ordered to
            # match _group_by_probe(X_test_s, ..., pids_test) iteration.
            n_kept = len(pids_test)
            y_prob_kept = np.zeros((n_kept, self.n_classes))
            mf_prob_kept = (np.zeros((n_kept, n_merfish), dtype=np.float32)
                            if mf_prob_all is not None else None)
            _i = 0
            for pid in np.unique(pids_test):
                m = pids_test == pid
                for c in chans_test[m]:
                    src = full_idx_lookup[(pid, c)]
                    y_prob_kept[_i] = y_prob_all[src]
                    if mf_prob_kept is not None:
                        mf_prob_kept[_i] = mf_prob_all[src]
                    _i += 1
            y_prob_all = y_prob_kept
            mf_prob_all = mf_prob_kept

        # Save MERFISH predictions (per-channel) + ground-truth, for ensemble eval.
        # Note: mf_prob_all is in test_probes-iteration order (sorted by pid via np.unique),
        # but we want X_test order (which matches self.df.loc[ifold==0] order). Build a
        # permutation that reorders mf_prob_all back into X_test/df order.
        if mf_prob_all is not None and pids_test is not None:
            test_mask_global = self.ifold == 0
            xyz_test_m = self.xyz_m[test_mask_global]
            cosmos_test = self.df.loc[test_mask_global, _acro_col].values
            mf_gt_test = self._xyz_to_merfish_fn(xyz_test_m, cosmos_test)
            # Permutation: row j of mf_prob_all corresponds to channel `permutation[j]` in X_test order
            permutation = np.concatenate([
                np.where(pids_test == pid)[0] for pid in np.unique(pids_test)
            ])
            mf_pred_xtest_order = np.empty_like(mf_prob_all)
            mf_pred_xtest_order[permutation] = mf_prob_all
            test_idx_df = self.df.loc[test_mask_global].index
            ct_cols = [f"CT{i}" for i in range(n_merfish - 1)] + ["void"]
            df_mf = pd.DataFrame(mf_pred_xtest_order, index=test_idx_df,
                                 columns=[f"pred_{c}" for c in ct_cols])
            for i, c in enumerate(ct_cols):
                df_mf[f"gt_{c}"] = mf_gt_test[:, i]
            df_mf["Cosmos_acronym"] = cosmos_test
            df_mf.to_parquet(self.save_dir / "merfish_predictions.pqt")
            np.save(self.save_dir / "merfish_ct_names.npy", np.array(ct_cols))
            print(f"    Saved merfish_predictions.pqt ({n_merfish} cell types incl. void)")

        return y_prob_all

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self.model_type == "nn":
            return self.predict_proba(X).argmax(axis=1)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model_type == "nn":
            device = self.device
            X_scaled = (X - self.feat_mean) / self.feat_std
            X_t = torch.tensor(X_scaled, dtype=torch.float32).to(device)
            self.model.eval()
            with torch.no_grad():
                logits = self.model(X_t)
                probs = torch.softmax(logits / self.temperature, dim=-1)
            return probs.cpu().numpy()
        return self.model.predict_proba(X)

    def _build_save_path(self, suffix: str, ext: str = ".pqt") -> Path:
        """Build standardized save path from hparams"""
        return self.save_dir / (
            f"{self.mapping}_{suffix}"
            f"_depth{self.add_depth}_resample{self.oversample}"
            f"_reweight{self.reweight}_target{self.add_target}"
            f"_tilt{self.tilt_correction}_filter{self.filter_data}"
            f"_laterality{self.laterality_correct}_copy{self.laterality_copy}{ext}"
        )

    def plot_confusion_matrix(
        self, y_true: np.ndarray, pred_probability: np.ndarray,
        suffix: str = "",
    ) -> None:
        """
        Plot the confusion matrix
        """
        converted_cosmos_labels = self.ba.regions.remap(
            self.labels, source_map=self.mapping, target_map="Cosmos"
        )
        label_sort_idx = np.argsort(converted_cosmos_labels)
        sorted_labels = converted_cosmos_labels[label_sort_idx]
        group_boundaries = np.where(np.diff(sorted_labels))[0] + 1

        reorder_map = {label_sort_idx[i]: i for i in range(len(label_sort_idx))}

        y_pred = np.argmax(pred_probability, axis=1)

        y_true_reordered = np.array([reorder_map[i] for i in y_true])
        y_pred_reordered = np.array([reorder_map[i] for i in y_pred])
        cm = confusion_matrix(y_true_reordered, y_pred_reordered, normalize="true")

        fig, axs = plt.subplots(1, 1, figsize=[15, 15], constrained_layout=True)

        cmap = "OrRd"
        norm = plt.Normalize(vmin=0, vmax=0.5)
        im = axs.imshow(cm, cmap=cmap, norm=norm, aspect="equal", interpolation=None)

        for k in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[k, j] > 0.1:
                    axs.text(
                        j,
                        k,
                        format(cm[k, j], ".2f"),
                        ha="center",
                        va="center",
                        color="black" if cm[k, j] < 0.5 else "white",
                    )

        acronyms = self.ba.regions.id2acronym(self.labels, mapping=self.mapping)
        acronyms_reordered = acronyms[label_sort_idx]
        axs.set_xticks(
            np.arange(len(self.labels)),
            labels=acronyms_reordered,
            rotation=45,
            ha="right",
        )
        axs.set_yticks(np.arange(len(self.labels)), labels=acronyms_reordered)
        axs.set_xlabel("Predicted label")
        axs.set_ylabel("True label")

        for boundary in group_boundaries:
            axs.axhline(boundary - 0.5, color="grey", linewidth=2)
            axs.axvline(boundary - 0.5, color="grey", linewidth=2)

        if suffix:
            axs.set_title(f"Confusion matrix ({suffix})")
        fig.colorbar(im, ax=axs, fraction=0.046, pad=0.04)
        plt.savefig(self._build_save_path(f"confusion_matrix{('_' + suffix) if suffix else ''}", ".png"))
        plt.show()

    def save(self) -> None:
        """Save prediction results with voltage features"""
        self.df = self.df.join(self.df_predictions, how="inner")
        self.df.to_parquet(
            self._build_save_path("predictions_with_voltage_features")
        )
        if self.model_type in ("nn", "transformer"):
            # Save model weights and feature scaler
            torch.save(self.model.state_dict(), self.save_dir / "best_model.pt")
            np.savez(
                self.save_dir / "feature_scaler.npz",
                mean=self.feat_mean, std=self.feat_std,
            )
            if self.model_type == "nn":
                model_config = {
                    "hidden_dims": self.hidden_dims,
                    "dropout": self.dropout,
                    "n_features": self.X.shape[1],
                    "n_classes": self.n_classes,
                    "temperature": self.temperature,
                    "model_type": "nn",
                }
            else:
                model_config = {
                    "d_model": self.d_model,
                    "n_heads": self.n_heads,
                    "n_transformer_layers": self.n_transformer_layers,
                    "dropout": self.dropout,
                    "n_features": self.X.shape[1],
                    "n_classes": self.n_classes,
                    "n_merfish": self.model.merfish_head.out_features if self.model.merfish_head is not None else 0,
                    "temperature": self.temperature,
                    "model_type": "transformer",
                }
            with open(self.save_dir / "config.json", "w") as f:
                json.dump(model_config, f, indent=2)
            print(f"  Saved {self.model_type} model to {self.save_dir}")

            # Self-describing manifest: everything an inference run needs to rebuild this model
            # and reproduce the training-time feature matrix. The packaging step in
            # sources/training/train_probe_transformer.py copies one of these per-seed
            # manifests up into the release's root ephysatlas_model.json.
            assert len(self.labels) == model_config["n_classes"], (
                f"label count {len(self.labels)} != n_classes {model_config['n_classes']}"
            )
            assert len(self.x_list) == model_config["n_features"], (
                f"feature count {len(self.x_list)} != n_features {model_config['n_features']}"
            )

            manifest = {
                "model_config": model_config,
                "weights_file": "best_model.pt",
                "scaler_file": "feature_scaler.npz",
                "features": list(self.x_list),
                "mapping": self.mapping,
                "labels": {
                    "ids": [int(i) for i in self.labels],
                    "acronyms": [
                        str(a)
                        for a in self.ba.regions.id2acronym(
                            self.labels, mapping=self.mapping
                        )
                    ],
                },
                "seed": int(self.seed),
                "preprocessing": {
                    "data_version": self.data_version,
                    "add_target": self.add_target,
                    "add_depth": self.add_depth,
                    "laterality_correct": self.laterality_correct,
                    "drop_feature": self.drop_feature,
                },
            }
            with open(self.save_dir / "ephysatlas_model.json", "w") as f:
                json.dump(manifest, f, indent=2)
