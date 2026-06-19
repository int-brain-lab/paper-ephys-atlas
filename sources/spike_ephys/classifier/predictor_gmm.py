from collections import defaultdict
from pathlib import Path
import pandas as pd
import numpy as np
import json
from imblearn.over_sampling import RandomOverSampler
from typing import List, Tuple
from collections import defaultdict
from sklearn.metrics import confusion_matrix, balanced_accuracy_score, f1_score
from sklearn.utils.class_weight import compute_sample_weight
import matplotlib.pyplot as plt
from xgboost import XGBClassifier
from iblutil.numerical import ismember
import ephys_atlas.features
import ephys_atlas.anatomy
import ephys_atlas.data
from spike_ephys.config import (
    LOCAL_DATA_PATH,
    FEATURE_LIST,
    BAD_INSERTION_LIST_PATH,
    OVERLAP_PID_PATH,
)
from spike_ephys.localizer.data_synthesis import SyntheticDataGenerator
from spike_ephys.gmm_decode_experiment import GMM_weight_generator
from anytree.importer import JsonImporter
import argparse


class Predictor:
    def __init__(
        self,
        hparams,
        local_data_path: str = LOCAL_DATA_PATH,
        feature_list: List[str] = FEATURE_LIST,
    ):  # path_features: str, atlas: str, mapping: str, feature_list:List[str], cross_validate: bool = True, n_splits: int = 5, upsample: bool = True, seed: int = 42):
        """
        Constructor for the Predictor class
        Args:
            atlas: brain atlas (e.g. EncodingAtlas())
            mapping: mapping of the brain atlas
        """
        self.data_version = hparams["data_version"]
        # self.hparams = hparams
        self.n_folds = hparams["n_folds"]
        self.seed = hparams["seed"]
        self.oversample = hparams["oversample"]
        self.reweight = hparams["reweight"]
        self.tilt_correction = hparams["tilt_correction"]
        assert not (self.oversample and self.reweight)
        self.save_dir = hparams["save_dir"]
        Path(self.save_dir).mkdir(parents=True, exist_ok=True)
        self.probe_geom = hparams["probe_geom"]

        self.add_depth = hparams["add_depth"]
        self.add_target = hparams["add_target"]
        self.laterality_correct = hparams[
            "laterality_correct"
        ]  # whether to correct the laterality of the insertion target locations
        self.laterality_copy = hparams["laterality_copy"]
        self.add_synthetic_data = hparams["add_synthetic_data"]
        self.n_synthetic_probes = hparams.get("n_synthetic_probes", 100)
        self.feature_list = feature_list
        self.add_gmm_components = hparams["add_gmm_components"]
        if self.add_gmm_components:
            self.gmm_weight_gen = GMM_weight_generator(neighbor_range=100)
        self.ba = ephys_atlas.anatomy.EncodingAtlas()
        print("Loading brain atlas...")

        if hparams["mapping"] == "greedy_parcellation":
            self.add_mapping(hparams["parcellation_path"], hparams["threshold"])
        assert hparams["mapping"] in self.ba.regions.mappings.keys()

        self.mapping = hparams["mapping"]
        self.filter_data = hparams[
            "filter_data"
        ]  # filter bad insertions with wrong alignment
        print("Loading data...")
        if hparams["add_gmm_components"]:
            assert (
                hparams["pid_list_path"] is not None
            ), "Please provide pid_list_path when adding gmm components!"
        self.df = self.load_data(local_data_path, hparams["pid_list_path"])
        print("Getting cross-validation folds...")
        self.get_cross_validation_folds()  # get cross-validation folds based on pids

    def add_mapping(self, parcellation_path: str, threshold: float) -> None:
        """
        Add a mapping to the brain atlas defined by the hierachical parcellation
        """
        # Load tree from the saved JSON file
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
        result.append(node.name)  # Store the node name or node itself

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
        pid_list_path: str | None = None,
    ) -> None:
        """
        Load the data
        """
        load_path = local_data_path + "/" + self.data_version

        df_features = pd.read_parquet(load_path + "/raw_ephys_features_denoised.pqt")

        if self.filter_data:
            with open(BAD_INSERTION_LIST_PATH, "r") as f:
                bad_insertion_list = json.load(f)
            df_features = df_features[
                ~df_features.index.get_level_values(0).isin(bad_insertion_list)
            ]

        if pid_list_path is not None:
            with open(pid_list_path, "r") as f:
                pid_list = json.load(f)
            # filter the dataframe to only contain the pids in the waveforms df
            df_features = df_features[
                df_features.index.get_level_values(0).isin(pid_list)
            ]

        if self.tilt_correction:
            channel_df_path = load_path + "/channels_tilt.pqt"
        else:
            channel_df_path = load_path + "/channels.pqt"
        df_features = df_features.merge(
            pd.read_parquet(channel_df_path),
            how="inner",
            right_index=True,
            left_index=True,
        )
        df_features = df_features.merge(
            pd.read_parquet(load_path + "/channels_labels.pqt").fillna(0),
            how="inner",
            right_index=True,
            left_index=True,
        )

        # df_features, _, _, _ = ephys_atlas.data.load_voltage_features(
        #     Path(local_data_path).joinpath("features", "2024_W50")
        # )

        if self.laterality_correct and (not self.laterality_copy):
            x_target = df_features["x_target"].values
            x_target_corrected = -np.abs(x_target)
            df_features["x_target"] = x_target_corrected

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

        return df_features

    def prepare_features(
        self,
        feature_list: List[str],
        weight_df: pd.DataFrame | None = None,
        fold: int | None = None,
    ) -> None:
        """Build X, y, folds index; optionally add GMM features."""
        flist = list(feature_list)  # copy to avoid mutating user-provided list
        if self.add_target and "micro-manipulator" not in flist:
            flist.append("micro-manipulator")

        x_list = sorted(ephys_atlas.features.voltage_features_set(flist))
        if "cor_ratio" not in x_list:
            x_list.append("cor_ratio")

        # synthetic features will use everything except target coords
        self.x_list_synth = [
            feat for feat in x_list if feat not in ["x_target", "y_target", "z_target"]
        ]
        self.synth_feature_indices = [
            i
            for i, feat in enumerate(x_list)
            if feat in ["x_target", "y_target", "z_target"]
        ]

        df_copy = self.df.copy()
        if self.add_gmm_components:
            assert (
                weight_df is not None
            ), "weight_df must be provided when add_gmm_components=True"

            # Track columns present before the merge
            cols_before = set(df_copy.columns)

            df_copy = df_copy.merge(
                weight_df,
                how="left",
                left_index=True,
                right_index=True,
                suffixes=("", "_gmm"),
            )

            # Determine the actual new columns that got added by the merge (with _gmm when collided)
            new_cols = [c for c in df_copy.columns if c not in cols_before]

            # Keep only numeric columns (XGBoost can handle NaNs but needs numeric dtypes)
            new_cols = [
                c for c in new_cols if pd.api.types.is_numeric_dtype(df_copy[c])
            ]

            # Append to feature list without duplicates, preserving order
            for c in new_cols:
                if c not in x_list:
                    x_list.append(c)
            print(f"Added {len(new_cols)} GMM component features.")
            print(f"saving the feature df used...")
            df_copy.to_parquet(
                Path(self.save_dir) / f"feature_df_with_gmm_fold_{fold}.pqt"
            )

        self.X = df_copy[x_list].values
        self.x_target_idx = x_list.index("x_target") if "x_target" in x_list else None

        id_name = f"{self.mapping}_id"
        self.labels, self.y = np.unique(df_copy[id_name].values, return_inverse=True)

        # pids & folds per row
        self.pids = df_copy.index.get_level_values(0).values
        self.ifold = np.array([self.fold_indices[pid] for pid in self.pids])

        # sanity check: every fold contains all classes (best-effort)
        for i in range(self.n_folds):
            classes_in_fold = np.unique(self.y[self.ifold == i])
            print(f"{len(classes_in_fold)} classes in fold {i}")
            if not set(np.unique(self.y)).issubset(set(classes_in_fold)):
                print(f"Warning: fold {i} is missing some classes.")

    def get_cross_validation_folds(self) -> None:
        """
        Make PID-based CV folds while filtering classes with too-few PIDs.
        """
        id_name = f"{self.mapping}_id"
        id_acronym = f"{self.mapping}_acronym"

        # base labels from current mapping
        labels_all = self.df[id_name].values
        unique_classes = np.unique(labels_all)
        unique_pids = self.df.index.get_level_values(0).unique().to_list()
        pids_arr = self.df.index.get_level_values(0).values

        # count unique PIDs per class
        pid_counts = np.zeros_like(unique_classes, dtype=int)
        for i, c in enumerate(unique_classes):
            pid_counts[i] = np.unique(pids_arr[labels_all == c]).size

        # keep only classes with at least n_folds*3 PIDs
        keep_classes = unique_classes[pid_counts >= self.n_folds * 3]
        print(
            f"Keeping {len(keep_classes)} classes with at least {self.n_folds * 3} PIDs"
        )

        # IMPORTANT: keep_classes are region IDs, not indices into self.labels
        mapping = self.ba.regions._mapping_from_regions_list(keep_classes)
        self.ba.regions.mappings[self.mapping] = mapping

        # remap df to this pruned mapping and recompute labels
        self.df[id_name] = self.ba.regions.remap(self.allen_aids, "Allen", self.mapping)
        self.df[id_acronym] = self.ba.regions.id2acronym(
            self.df[id_name], mapping=self.mapping
        )

        # drop rows that remap to unknown (e.g., 0) if any
        mask_keep = np.isin(self.df[id_name].values, keep_classes)
        if not mask_keep.all():
            self.df = self.df[mask_keep]

        # recompute after pruning
        labels_all = self.df[id_name].values
        unique_classes = np.unique(labels_all)
        unique_pids = self.df.index.get_level_values(0).unique().to_list()
        pids_arr = self.df.index.get_level_values(0).values

        # group PIDs by classes they contain
        pid_class_map: dict[str, np.ndarray] = {}
        for pid in unique_pids:
            pid_classes = np.unique(labels_all[pids_arr == pid])
            pid_class_map[pid] = pid_classes

        # for each class, collect PIDs that include it
        class_pid_map: dict[int, list[str]] = defaultdict(list)
        for pid, classes in pid_class_map.items():
            for c in classes:
                class_pid_map[c].append(pid)

        # shuffle PIDs per class (seeded)
        rng = np.random.default_rng(self.seed)
        for c in class_pid_map:
            class_pid_map[c] = list(set(class_pid_map[c]))
            rng.shuffle(class_pid_map[c])

        # round-robin distribute PIDs to folds prioritizing class coverage
        folds: list[list[str]] = [[] for _ in range(self.n_folds)]
        pid_used: set[str] = set()
        for c in unique_classes:
            for i, pid in enumerate(class_pid_map[c]):
                if pid not in pid_used:
                    folds[i % self.n_folds].append(pid)
                    pid_used.add(pid)

        # add any remaining PIDs to the smallest fold
        for pid in unique_pids:
            if pid not in pid_used:
                min_fold = min(range(self.n_folds), key=lambda k: len(folds[k]))
                folds[min_fold].append(pid)
                pid_used.add(pid)

        # fold index map
        self.folds = folds  # idx -> list[pid]
        self.fold_indices = {
            pid: i for i, fold in enumerate(folds) for pid in fold
        }  # pid -> idx

    def compute_gmm_components(self, train_pids: list[str]) -> pd.DataFrame:
        """
        Add GMM components as additional features
        """
        weight_df = self.gmm_weight_gen.get_weight_df(train_pids)
        return weight_df

    def fit(self, visualize: bool = True, save_results: bool = True) -> None:
        """
        Fit the model to the data with cross-validation
        """
        # columns are region IDs (self.labels computed inside prepare_features)
        self.df_predictions = pd.DataFrame(index=self.df.index)

        for i in range(self.n_folds):
            print(f"Fold {i+1}/{self.n_folds}")
            print("Fitting model...")
            weight_df = None  # ensure defined regardless of add_gmm_components

            # GMM features computed on TRAIN PIDs (not the held-out fold)
            if self.add_gmm_components:
                train_pids = [
                    pid for j, fold in enumerate(self.folds) if j != i for pid in fold
                ]
                weight_df = self.compute_gmm_components(train_pids)

            # updarte X, y, ifold based on the filtered df
            self.prepare_features(self.feature_list, weight_df=weight_df, fold=i)

            train_idx = self.ifold != i
            test_idx = self.ifold == i

            X_train, y_train = self.X[train_idx], self.y[train_idx]
            X_test, y_test = self.X[test_idx], self.y[test_idx]

            if self.add_synthetic_data:
                print("Generating synthetic data...")
                synth_generator = SyntheticDataGenerator(normalize_agea="train")
                assert len(self.df) == self.X.shape[0]
                df_train = self.df.iloc[train_idx]
                synth_generator.train(df_train, self.x_list_synth)
                synth_target, synth_features, synth_loc = (
                    synth_generator.generate_synthetic_data(
                        n_probes=self.n_synthetic_probes
                    )
                )
                synth_features = synth_features.reshape(-1, len(self.x_list_synth))
                # filter all the synth_features with any NaN values
                valid_idx = ~np.isnan(synth_features).any(axis=1)
                synth_features = synth_features[valid_idx]
                synth_target = synth_target.reshape(-1, 3)
                synth_target = synth_target[valid_idx]
                synth_loc = synth_loc.reshape(-1, 3)
                synth_loc = synth_loc[valid_idx]
                print(
                    f"Adding {self.n_synthetic_probes} synthetic probes to training data..."
                )
                # convert the synthetic locations to the region labels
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
                # add the [x_target, y_target, z_target] back to the synthesized features
                synth_features_full = np.zeros(
                    (synth_features.shape[0], self.X.shape[1])
                )
                synth_features_full[:, self.synth_feature_indices] = synth_target
                feat_idx = [
                    i
                    for i in range(self.X.shape[1])
                    if i not in self.synth_feature_indices
                ]
                synth_features_full[:, feat_idx] = synth_features
                # plot and save the distributions of X_train and synth_features_full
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
                    + f"/feature_distribution_fold{i+1}_n_synthetic_probes_{self.n_synthetic_probes}.png"
                )

                # plot the distribution of labels before and after adding synthetic data
                fig, ax = plt.subplots(1, 2, figsize=(10, 5))
                unique, counts = np.unique(y_train, return_counts=True)
                ax[0].bar(unique, counts)
                ax[0].set_title("Training data label distribution")
                ax[0].set_xticks(np.arange(len(self.labels)))
                ax[0].set_xticklabels(
                    self.ba.regions.id2acronym(
                        self.labels[unique], mapping=self.mapping
                    ),
                    rotation=90,
                )
                unique, counts = np.unique(synth_y, return_counts=True)
                ax[1].bar(unique, counts)
                ax[1].set_title("Synthetic data label distribution")
                ax[1].set_xticks(np.arange(len(self.labels)))
                ax[1].set_xticklabels(
                    self.ba.regions.id2acronym(
                        self.labels[unique], mapping=self.mapping
                    ),
                    rotation=90,
                )

                plt.tight_layout()
                plt.savefig(
                    self.save_dir
                    + f"/label_distribution_fold{i+1}_n_synthetic_probes_{self.n_synthetic_probes}.png"
                )

                X_train = np.vstack([X_train, synth_features_full])
                y_train = np.hstack([y_train, synth_y])

            if (
                self.laterality_correct and self.laterality_copy
            ):  # does not have logic to deal with laterality_correct only when adding synthetic data
                # augment the training data by flipping the x_target sign
                X_train_flipped = X_train.copy()
                X_train_flipped[:, self.x_target_idx] = -X_train_flipped[
                    :, self.x_target_idx
                ]
                X_train = np.vstack([X_train, X_train_flipped])
                y_train = np.hstack([y_train, y_train])

            if self.oversample:
                resample = RandomOverSampler(random_state=self.seed)
                resample_idx, _ = resample.fit_resample(
                    np.arange(len(y_train)).reshape(-1, 1), y_train
                )
                resample_idx = resample_idx.ravel()
                X_train = X_train[resample_idx, :]
                y_train = y_train[resample_idx]
                sample_weights = None
            elif self.reweight:
                sample_weights = compute_sample_weight(
                    class_weight="balanced",
                    y=y_train,
                )
            else:
                sample_weights = None

            y_prob = self.fit_fold(X_train, y_train, X_test, sample_weights)
            y_pred = np.argmax(y_prob, axis=1)
            print("Balanced accuracy:", balanced_accuracy_score(y_test, y_pred))
            print("F1 score:", f1_score(y_test, y_pred, average="macro"))

            # ensure columns exist before assignment
            for c in self.labels:
                if c not in self.df_predictions.columns:
                    self.df_predictions[c] = np.nan
            self.df_predictions.iloc[self.ifold == i, :] = y_prob

        if visualize:
            self.plot_confusion_matrix(self.y, self.df_predictions.values)

        if save_results:
            self.save()

    def fit_fold(self, X_train, y_train, X_test, sample_weights: None) -> np.ndarray:
        """
        Fit the model to the data with a single fold
        """
        self.model = XGBClassifier()
        self.model.fit(X_train, y_train, sample_weight=sample_weights)
        y_prob = self.model.predict_proba(X_test)
        return y_prob

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the labels
        Args:
            X: input features
        Returns:
            y: predicted labels
        """
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict the probabilities
        Args:
            X: input features
        Returns:
            y: predicted probabilities
        """
        return self.model.predict_proba(X)

    def plot_confusion_matrix(
        self, y_true: np.ndarray, pred_probability: np.ndarray
    ) -> None:
        """
        Plot the confusion matrix
        Args:
            y_true: true labels
            y_pred: predicted labels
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

        # Plot confusion matrix
        cmap = "OrRd"
        norm = plt.Normalize(vmin=0, vmax=0.5)
        im = axs.imshow(cm, cmap=cmap, norm=norm, aspect="equal", interpolation=None)

        # Add text labels to cells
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

        # Set ticks and labels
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

        # Draw segmentation lines for hierarchical groups
        for boundary in group_boundaries:
            axs.axhline(boundary - 0.5, color="grey", linewidth=2)  # Horizontal line
            axs.axvline(boundary - 0.5, color="grey", linewidth=2)  # Vertical line

        # Add colorbar
        fig.colorbar(im, ax=axs, fraction=0.046, pad=0.04)
        save_name = f"{self.mapping}_confusion_matrix_depth{self.add_depth}_resample{self.oversample}_reweight{self.reweight}_target{self.add_target}_tilt{self.tilt_correction}_filter{self.filter_data}_laterality{self.laterality_correct}_copy{self.laterality_copy}.png"
        plt.savefig(self.save_dir + "/" + save_name)
        plt.show()

    def save(self) -> None:
        """
        save the prediction results, save the results with voltage features
        """
        self.df = self.df.join(self.df_predictions, how="inner")
        save_name = f"{self.mapping}_predictions_with_voltage_features_depth{self.add_depth}_resample{self.oversample}_reweight{self.reweight}_target{self.add_target}_tilt{self.tilt_correction}_filter{self.filter_data}_laterality{self.laterality_correct}_copy{self.laterality_copy}.pqt"
        self.df.to_parquet(self.save_dir + "/" + save_name)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Predictor with adjustable hparams"
    )

    # Add arguments corresponding to your hparams
    parser.add_argument("--data_version", type=str, default="2025_W27")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--reweight", action="store_false")
    parser.add_argument("--tilt_correction", action="store_true")
    parser.add_argument("--mapping", type=str, default="Cosmos")
    parser.add_argument(
        "--parcellation_path",
        type=str,
        default="/mnt/sdceph/users/hyu10/ephys-atlas/probe_localizer/parcellation_test/parcellation_f1_0_6.json",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/mnt/sdceph/users/hyu10/ephys-atlas/all_insertions_cosmos_spontaneous",
    )
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--probe_geom", type=str, default="NP1")
    parser.add_argument("--add_depth", action="store_true")
    parser.add_argument("--add_target", action="store_false")
    parser.add_argument("--filter_data", action="store_false")
    parser.add_argument("--laterality_correct", action="store_false")
    parser.add_argument("--laterality_copy", action="store_false")
    parser.add_argument("--add_synthetic_data", action="store_true")
    parser.add_argument("--n_synthetic_probes", type=int, default=5000)
    parser.add_argument("--add_gmm_components", action="store_true")
    parser.add_argument("--pid_list_path", type=str, default=None)

    return parser.parse_args()


def main():
    args = parse_args()

    # Build hparams dictionary from args
    hparams = vars(args)  # convert Namespace -> dict

    predictor = Predictor(hparams)
    predictor.fit()


if __name__ == "__main__":
    main()
