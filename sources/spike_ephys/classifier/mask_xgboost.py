from xgboost import XGBModel, train, Booster
from xgboost.sklearn import XGBClassifier as XGBClassifierBase
from xgboost.callback import TrainingCallback
from xgboost.core import DMatrix

# from xgboost.compat import _deprecate_positional_args

from sklearn.utils.validation import _check_sample_weight
from sklearn.base import ClassifierMixin
from typing import Any, Dict, Optional, Sequence, Tuple, Union
import numpy as np


class MaskedXGBClassifier(XGBClassifierBase):
    # @_deprecate_positional_args
    def __init__(
        self,
        *,
        objective: Union[str, None] = None,
        n_classes: Optional[int] = None,
        hierarchy_weight: float = 0.0,
        # mask: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(objective=objective or "multi:softprob", **kwargs)
        self.n_classes = n_classes
        self.hierarchy_weight = hierarchy_weight
        # self.mask = mask

    def _more_tags(self) -> Dict[str, bool]:
        tags = super()._more_tags()
        tags["multilabel"] = False
        return tags

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags_dict = self._more_tags()
        tags.classifier_tags.multi_label = tags_dict["multilabel"]
        return tags

    @staticmethod
    def auto_hierarchy_map(class_ids, target_mapping="Cosmos"):
        """Auto-generate a fine-to-coarse mapping using the Allen atlas hierarchy.

        Uses iblatlas BrainRegions.remap() to map any fine-level region IDs to
        a coarser parcellation level (e.g. Cosmos, Beryl, Draco).

        Args:
            class_ids: list of Allen atlas region IDs (one per class index)
            target_mapping: name of the coarser parcellation level to map to
                (e.g. "Cosmos", "Beryl", "Draco")

        Returns:
            dict mapping fine atlas ID -> coarse atlas ID
        """
        from iblatlas.regions import BrainRegions

        br = BrainRegions()
        coarse_ids = br.remap(
            np.array(class_ids), source_map="Allen", target_map=target_mapping
        )
        return dict(zip(class_ids, coarse_ids.tolist()))

    def _build_hierarchy_mapping(self, class_ids, hierarchy_map=None,
                                 target_mapping="Cosmos"):
        """Build aggregation matrix mapping fine classes to coarse parent groups.

        Args:
            class_ids: list of atlas IDs, one per class index (e.g. Draco or
                greedy parcellation region IDs)
            hierarchy_map: dict mapping fine atlas ID -> coarse group ID.
                If None, auto-generated via iblatlas remap to target_mapping.
            target_mapping: coarse parcellation level used when hierarchy_map
                is None (e.g. "Cosmos", "Beryl", "Draco")

        Returns:
            agg_matrix: (num_fine, num_coarse) binary aggregation matrix
            fine_to_coarse: (num_fine,) array mapping fine class index -> coarse index
        """
        if hierarchy_map is None:
            hierarchy_map = self.auto_hierarchy_map(class_ids, target_mapping)

        parent_labels = [str(hierarchy_map[cid]) for cid in class_ids]

        unique_parents = sorted(set(parent_labels))
        parent_to_idx = {label: i for i, label in enumerate(unique_parents)}

        num_fine = len(class_ids)
        num_coarse = len(unique_parents)

        agg_matrix = np.zeros((num_fine, num_coarse), dtype=np.float32)
        fine_to_coarse = np.zeros(num_fine, dtype=int)

        for k, pl in enumerate(parent_labels):
            cidx = parent_to_idx[pl]
            agg_matrix[k, cidx] = 1.0
            fine_to_coarse[k] = cidx

        return agg_matrix, fine_to_coarse

    def _masked_softmax_objective(self, mask, num_class, sample_weight,
                                  agg_matrix=None, fine_to_coarse=None,
                                  hierarchy_weight=0.0):
        def obj(preds: np.ndarray, dtrain: DMatrix):
            labels = dtrain.get_label().astype(int)
            preds = preds.reshape(-1, num_class)
            n = len(labels)

            exp_preds = np.exp(preds - np.max(preds, axis=1, keepdims=True))
            if mask is not None:
                exp_preds[~mask] = 0.0
                exp_preds += 1e-16

            probs = exp_preds / np.sum(exp_preds, axis=1, keepdims=True)

            one_hot = np.zeros_like(probs)
            one_hot[np.arange(n), labels] = 1

            grad = probs - one_hot
            hess = 2 * probs * (1 - probs)

            # Hierarchical (Cosmos-level) cross-entropy
            if agg_matrix is not None and hierarchy_weight > 0:
                # Aggregate fine probs to cosmos level
                cosmos_probs = probs @ agg_matrix  # (N, num_cosmos)

                # True cosmos label for each sample
                cosmos_labels_arr = fine_to_coarse[labels]  # (N,)
                true_cosmos_probs = cosmos_probs[np.arange(n), cosmos_labels_arr]

                # cosmos_mask[n, k] = 1 if fine class k belongs to the true cosmos
                # class of sample n
                cosmos_mask = agg_matrix[:, cosmos_labels_arr].T  # (N, num_class)

                # dL_cosmos/dz_k = p_k * (1 - cosmos_mask[n,k] / q_true[n])
                r = cosmos_mask / (true_cosmos_probs[:, None] + 1e-16)
                cosmos_grad = probs * (1.0 - r)
                cosmos_hess = 2 * probs * (1 - probs)

                grad += hierarchy_weight * cosmos_grad
                hess += hierarchy_weight * cosmos_hess

            if sample_weight is not None:
                sw = np.asarray(sample_weight)
                grad *= sw[:, None]
                hess *= sw[:, None]
            if mask is not None:
                grad[~mask] = 0.0
                hess[~mask] = 1e-16
            return grad, hess

        return obj

    # @_deprecate_positional_args
    def fit(
        self,
        X,
        y,
        *,
        sample_weight: Optional[np.ndarray] = None,
        base_margin: Optional[np.ndarray] = None,
        eval_set: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        verbose: Optional[Union[bool, int]] = True,
        xgb_model: Optional[Union[Booster, str, XGBModel]] = None,
        sample_weight_eval_set: Optional[Sequence[np.ndarray]] = None,
        base_margin_eval_set: Optional[Sequence[np.ndarray]] = None,
        feature_weights: Optional[np.ndarray] = None,
        mask: Optional[np.ndarray] = None,
        class_ids: Optional[list] = None,
        hierarchy_map: Optional[dict] = None,
        target_mapping: str = "Cosmos",
    ) -> "MaskedXGBClassifier":

        if mask is None:
            mask = np.ones(len(y), dtype=bool)

        y = np.asarray(y)
        self.n_classes_ = len(np.unique(y))

        params = self.get_xgb_params()
        # params["objective"] = "multi:softprob"
        params["num_class"] = self.n_classes_

        sample_weight_checked = _check_sample_weight(sample_weight, X)

        dtrain = DMatrix(
            X,
            label=y,
            weight=sample_weight_checked,
            base_margin=base_margin,
            feature_weights=feature_weights,
            nthread=self.n_jobs,
        )

        evals = []
        if eval_set is not None:
            for i, (X_val, y_val) in enumerate(eval_set):
                dval = DMatrix(
                    X_val,
                    label=y_val,
                    weight=(
                        None
                        if sample_weight_eval_set is None
                        else sample_weight_eval_set[i]
                    ),
                    base_margin=(
                        None
                        if base_margin_eval_set is None
                        else base_margin_eval_set[i]
                    ),
                    nthread=self.n_jobs,
                )
                evals.append((dval, f"validation_{i}"))

        # Build hierarchy mapping if enabled
        agg_matrix = None
        fine_to_coarse = None
        if class_ids is not None and self.hierarchy_weight > 0:
            agg_matrix, fine_to_coarse = self._build_hierarchy_mapping(
                class_ids, hierarchy_map, target_mapping
            )

        self._Booster = train(
            params,
            dtrain,
            self.get_num_boosting_rounds(),
            evals=evals,
            early_stopping_rounds=self.early_stopping_rounds,
            evals_result={},
            obj=self._masked_softmax_objective(
                mask, self.n_classes_, sample_weight_checked,
                agg_matrix=agg_matrix, fine_to_coarse=fine_to_coarse,
                hierarchy_weight=self.hierarchy_weight,
            ),
            verbose_eval=verbose,
            xgb_model=xgb_model,
            callbacks=self.callbacks,
        )

        return self

    def predict_proba(self, X):
        dtest = DMatrix(X, nthread=self.n_jobs)
        return self._Booster.predict(dtest)

    def predict(self, X):
        return np.argmax(self.predict_proba(X), axis=1)
