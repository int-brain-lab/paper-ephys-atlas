from anytree import Node
from anytree.exporter import JsonExporter
from spike_ephys.utils.atlas_utils import RegionParcellator
from spike_ephys.config import PATH_FEATURES, FEATURE_LIST, TRAIN_VAL_TEST_PID_DIR
from pathlib import Path
import pandas as pd
import numpy as np
from xgboost import (
    XGBClassifier,
)  # pip install xgboost  # https://xgboost.readthedocs.io/en/stable/prediction.html

from iblutil.numerical import ismember
import ephys_atlas.anatomy
import ephys_atlas.features
import ephys_atlas.data
from imblearn.over_sampling import RandomOverSampler
from sklearn.metrics import balanced_accuracy_score, f1_score


def get_n_folds(y, pids, n_folds, seed=42):
    """
    Get n_folds for cross-validation, ensuring that each fold contains at least one pid with y
    """

    unique_pids = np.unique(pids)

    # Identify pids with at least one y == 1
    pids_with_1 = np.array([pid for pid in unique_pids if np.any(y[pids == pid] == 1)])
    pids_with_0 = np.array([pid for pid in unique_pids if np.all(y[pids == pid] == 0)])

    # Shuffle both groups
    np.random.seed(seed)
    np.random.shuffle(pids_with_1)
    np.random.shuffle(pids_with_0)

    # Create folds ensuring at least one pid with y == 1 in each fold
    folds = [[] for _ in range(n_folds)]

    # First, distribute pids_with_1 to ensure each fold gets at least one
    for i, pid in enumerate(pids_with_1):
        folds[i % n_folds].append(pid)

    # Then, distribute pids_with_0
    for i, pid in enumerate(pids_with_0):
        folds[i % n_folds].append(pid)

    # Convert to array and shuffle within each fold
    for i in range(n_folds):
        np.random.shuffle(folds[i])

    # Assign fold indices
    fold_indices = {}
    for i, fold in enumerate(folds):
        for pid in fold:
            fold_indices[pid] = i

    # Assign fold numbers to each pid
    ifold = np.array([fold_indices[pid] for pid in pids])

    for i in range(n_folds):
        try:
            assert np.unique(y[ifold == i]).size > 1
        except:
            import pdb

            pdb.set_trace()

    return ifold


def train_binary_classifier(X, y, pids, n_folds=5, train_mask=None, val_mask=None):
    """
    X: the feature inputs (N_parent x F)
    y: binary label indicating whether the channel belongs to the subregion
    pids: the pids of the channels included
    train_mask, val_mask: optional boolean arrays over rows. When both given,
        skip CV and do a single train-on-train, eval-on-val pass.
    """
    if train_mask is not None and val_mask is not None:
        x_train = X[train_mask, :]
        y_train = y[train_mask]
        x_val = X[val_mask, :]
        y_val = y[val_mask]

        assert (y_train == 1).any() and (y_train == 0).any()
        assert (y_val == 1).any() and (y_val == 0).any()

        resample = RandomOverSampler(random_state=42)
        resample_idx, _ = resample.fit_resample(
            np.arange(len(y_train)).reshape(-1, 1), y_train
        )
        resample_idx = resample_idx.ravel()
        x_train = x_train[resample_idx, :]
        y_train = y_train[resample_idx]

        classifier = XGBClassifier(device="cpu", verbosity=2)
        classifier.fit(x_train, y_train)
        predictions = classifier.predict(x_val)
        return balanced_accuracy_score(y_val, predictions), f1_score(
            y_val, predictions, average="macro"
        )

    ifold = get_n_folds(y, pids, n_folds)  # get the fold indices

    predictions = np.zeros(y.shape)
    for i in range(n_folds):
        test_idx = ifold == i
        train_idx = ~test_idx
        x_train = X[train_idx, :]
        x_test = X[test_idx, :]
        y_train = y[train_idx]
        y_test = y[test_idx]

        assert len(y_train == 1) > 0
        assert len(y_test == 1) > 0

        resample = RandomOverSampler(random_state=42 + i)
        resample_idx, _ = resample.fit_resample(
            np.arange(len(y_train)).reshape(-1, 1), y_train
        )

        resample_idx = resample_idx.ravel()
        x_train = x_train[resample_idx, :]
        y_train = y_train[resample_idx]

        classifier = XGBClassifier(device="cpu", verbosity=2)
        # fit model
        classifier.fit(x_train, y_train)

        predictions[test_idx] = classifier.predict(x_test)
    return balanced_accuracy_score(y, predictions), f1_score(
        y, predictions, average="macro"
    )


class GreedyRegionParcellation:
    def __init__(
        self,
        path_features: str = PATH_FEATURES,
        feature_list: list = FEATURE_LIST,
        n_folds: int = 2,
        metric: str = "f1",
        threshold: float = 0.6,
        split_dir: str = None,
        save_dir: str = ".",
        eval_split: str = "val",
    ):
        """
        eval_split: which preset split to use for the eval (F1) side.
            'val'  -> fit on train.txt PIDs, eval on val.txt PIDs (test held out).
            'test' -> fit on train.txt + val.txt PIDs, eval on test.txt PIDs.
        """
        if eval_split not in ("val", "test"):
            raise ValueError(f"eval_split must be 'val' or 'test', got {eval_split!r}")
        self.root = Node("Root")
        self.ba = ephys_atlas.anatomy.EncodingAtlas()

        self.region_parcellator = RegionParcellator()
        self.split_dir = split_dir
        self.eval_split = eval_split
        self.train_mask = None
        self.val_mask = None
        self.load_data(path_features, feature_list)
        self.n_folds = n_folds
        self.metric = metric
        self.threshold = threshold
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

    def load_data(
        self, path_features: str = PATH_FEATURES, feature_list: list = FEATURE_LIST
    ) -> None:
        """
        Load the data
        """
        path_features = Path(path_features)
        df_features = pd.read_parquet(path_features / "raw_ephys_features_denoised.pqt")
        df_features = df_features.merge(
            pd.read_parquet(path_features / "channels.pqt"),
            how="inner",
            right_index=True,
            left_index=True,
        )
        df_features = df_features.merge(
            pd.read_parquet(path_features / "channels_labels.pqt").fillna(0),
            how="inner",
            right_index=True,
            left_index=True,
        )

        # list of features to use
        x_list = sorted(
            set(ephys_atlas.features.voltage_features_set(feature_list))
            | {"cor_ratio"}
        )

        # df_features["outside"] = df_features["labels"] == 3
        # x_list.append("outside")

        if self.split_dir is not None:
            split_dir = Path(self.split_dir)
            train_pids = set(np.loadtxt(split_dir / "train.txt", dtype=str).tolist())
            val_pids = set(np.loadtxt(split_dir / "val.txt", dtype=str).tolist())
            test_pids = set(np.loadtxt(split_dir / "test.txt", dtype=str).tolist())
            # avoid leakage: drop overlap with val/test from train
            train_pids -= val_pids | test_pids

            if self.eval_split == "val":
                fit_pids, eval_pids = train_pids, val_pids
                holdout_pids = test_pids
            else:  # 'test'
                fit_pids, eval_pids = train_pids | val_pids, test_pids
                holdout_pids = set()

            keep = df_features.index.get_level_values(0).isin(fit_pids | eval_pids)
            n_before = len(df_features)
            df_features = df_features[keep]
            print(
                f"split filter ({self.eval_split}-eval): kept "
                f"{len(df_features)}/{n_before} channels "
                f"(fit={len(fit_pids)} pids, eval={len(eval_pids)} pids, "
                f"held out={len(holdout_pids)} pids)"
            )
            pid_lvl = df_features.index.get_level_values(0)
            self.train_mask = np.asarray(pid_lvl.isin(fit_pids))
            self.val_mask = np.asarray(pid_lvl.isin(eval_pids))

        self.pids = df_features.index.get_level_values(0)
        self.X = df_features.loc[:, x_list].values
        self.allen_aids = self.ba.get_labels(
            df_features.loc[:, ["x", "y", "z"]].values, mode="clip"
        )

    def _sub_masks(self, region_index):
        if self.train_mask is None:
            return None, None
        return self.train_mask[region_index], self.val_mask[region_index]

    def _can_split_eval(self, y, train_mask_sub, val_mask_sub):
        """At least one positive and one negative on both train and val."""
        if train_mask_sub is None:
            return True
        y_t = y[train_mask_sub]
        y_v = y[val_mask_sub]
        return (
            y_t.size > 0
            and y_v.size > 0
            and (y_t == 1).any()
            and (y_t == 0).any()
            and (y_v == 1).any()
            and (y_v == 0).any()
        )

    def dfs_search(self, parent_node, region_aid, region_index):
        sub_structures = self.region_parcellator.level_parcellate(region_aid)
        self.ba.regions.mappings["sub_parcellation"] = (
            self.ba.regions._mapping_from_regions_list(
                np.array(sub_structures["next_level_indices"]), lateralize=False
            )
        )
        new_aids = self.ba.regions.remap(
            self.allen_aids[region_index], "Allen", "sub_parcellation"
        )

        unique_new_aids = sub_structures["next_level_indices"]
        train_sub, val_sub = self._sub_masks(region_index)

        for i in range(len(unique_new_aids)):
            subregion_idx = np.where(new_aids == unique_new_aids[i])[0]
            y = new_aids == unique_new_aids[i]
            n_unique_pids = np.unique(self.pids[region_index[y]]).size
            n_unique_pids_outside = np.unique(self.pids[region_index[~y]]).size

            if (
                (len(np.unique(y)) < 2)
                | (n_unique_pids < 5)
                | (n_unique_pids_outside < 5)
            ):
                continue
            if not self._can_split_eval(y, train_sub, val_sub):
                print(
                    f"skip {sub_structures['next_level_acronym'][i]}: "
                    f"insufficient class coverage in train/val"
                )
                continue
            print(
                f"training binary classfier for region {sub_structures['next_level_acronym'][i]} (n = {np.sum(y)}, n_pids = {n_unique_pids})..."
            )
            acc, f1 = train_binary_classifier(
                self.X[region_index], y, self.pids[region_index],
                n_folds=self.n_folds,
                train_mask=train_sub, val_mask=val_sub,
            )
            print(f"binary_classifier has an average accuracy of {acc}, f1 of {f1}")

            if self.metric == "f1":
                val = f1
            elif self.metric == "acc":
                val = acc
            else:
                raise ValueError("metric not recognized")

            n_pids_neg = np.unique(self.pids[region_index[~y]]).size
            child = Node(
                sub_structures["next_level_acronym"][i],
                parent=parent_node,
                edge_value=val,
                f1=float(f1),
                balanced_acc=float(acc),
                n_pos=int(np.sum(y)),
                n_neg=int(np.sum(~y)),
                n_pids_pos=int(n_unique_pids),
                n_pids_neg=int(n_pids_neg),
            )
            if val > self.threshold:
                self.dfs_search(child, unique_new_aids[i], region_index[subregion_idx])

    def run(self):
        # get the root node
        root = self.root

        cosmos_aids = self.ba.regions.remap(self.allen_aids, "Allen", "Cosmos")
        print(self.ba.regions.id2acronym(np.unique(cosmos_aids), mapping="Cosmos"))
        for aid in np.unique(cosmos_aids):
            region_idx = np.where(cosmos_aids == aid)[0]
            y = cosmos_aids == aid
            acronym = self.ba.regions.id2acronym(aid, mapping="Cosmos")[0]
            print(
                f"training binary classfier for region {acronym} (n = {np.sum(y)})..."
            )
            acc, f1 = train_binary_classifier(
                self.X, y, self.pids, n_folds=self.n_folds,
                train_mask=self.train_mask, val_mask=self.val_mask,
            )
            print(f"binary_classifier has an average accuracy of {acc}, f1 of {f1}")

            n_pids_pos = np.unique(self.pids[y]).size
            n_pids_neg = np.unique(self.pids[~y]).size
            cosmos_region_node = Node(
                acronym, parent=root, edge_value=acc,
                f1=float(f1),
                balanced_acc=float(acc),
                n_pos=int(np.sum(y)),
                n_neg=int(np.sum(~y)),
                n_pids_pos=int(n_pids_pos),
                n_pids_neg=int(n_pids_neg),
            )
            if (
                acronym != "void_fluid"
            ):  # skip the void_fluid region, revise later to exclude all the additional regions
                self.dfs_search(cosmos_region_node, aid, region_idx)

        # Save tree structure as JSON
        exporter = JsonExporter(indent=2, sort_keys=True)

        th_str = str(self.threshold).replace(".", "_")
        suffix = "_split" if self.split_dir is not None else ""
        save_name = f"parcellation_{self.metric}_{th_str}{suffix}.json"
        save_path = self.save_dir / save_name
        with open(save_path, "w") as f:
            f.write(exporter.export(root))
        print(f"saved parcellation tree -> {save_path}")
