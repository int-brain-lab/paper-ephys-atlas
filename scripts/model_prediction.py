

# %% Predict with a trained ProbeTransformer on a new features table.
import json
import numpy as np, pandas as pd, torch
from pathlib import Path
from spike_ephys.localizer.end_to_end import ProbeTransformer
from ephysatlas.data import read_features_from_disk
import logging
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)



def predict_from_one_model(model_path, df_features):
    """Predict region labels for a new features table, using a trained model.

    Args:
    """
    manifest = json.loads((model_path / "ephysatlas_model.json").read_text())
    assert manifest["model_config"]["model_type"] == "transformer"
    model = ProbeTransformer(
        n_features=manifest["model_config"]["n_features"], n_classes=manifest["model_config"]["n_classes"],
        d_model=manifest["model_config"]["d_model"], n_heads=manifest["model_config"]["n_heads"],
        n_layers=manifest["model_config"]["n_transformer_layers"], dropout=manifest["model_config"]["dropout"],
        n_merfish=manifest["model_config"]["n_merfish"],
    )

    model.load_state_dict(torch.load(model_path / manifest["weights_file"], map_location="cpu"))
    model.eval()
    sc = np.load(model_path / manifest["scaler_file"])
    feat_mean, feat_std = sc["mean"], sc["std"]

    finite = np.isfinite(df_features.loc[:, manifest["features"]].to_numpy(dtype=float)).all(axis=1)
    if not finite.all():
        logger.warning("Dropping %d of %d channels (%.1f%%) with NaN/Inf features",
                        (~finite).sum(), len(df_features), 100 * (~finite).mean())
    df_features = df_features[finite]

    X = (df_features.loc[:, manifest["features"]].values - feat_mean) / feat_std
    probs = np.zeros((len(df_features), manifest["model_config"]["n_classes"]), dtype=np.float32)

    pids  = df_features.index.get_level_values(0).to_numpy()
    depths = df_features["axial_um"].to_numpy()

    with torch.no_grad():
        for pid in np.unique(pids):
            m = pids == pid
            X_t   = torch.tensor(X[m], dtype=torch.float32).unsqueeze(0)      # (1, L, F)
            pos_t = torch.tensor(depths[m], dtype=torch.float32).unsqueeze(0)
            logits, _ = model(X_t, pos_t)        # no mask: B=1, nothing is padded
            probs[m] = torch.softmax(logits[0] / manifest["model_config"]["temperature"], dim=-1).numpy()

    region_ids = np.asarray(manifest["labels"]["ids"])
    acronyms = np.asarray(manifest["labels"]["acronyms"])
    out = pd.DataFrame(probs, index=df_features.index, columns=acronyms)
    out["pred_id"] = region_ids[probs.argmax(1)]
    out["pred_acronym"] = acronyms[probs.argmax(1)]

    y_true = df_features[f"{manifest['mapping']}_id"].to_numpy(dtype=int)
    y_pred = out["pred_id"].to_numpy(dtype=int)
    logger.info(f"Accuracy of predictions compared to ground truth {accuracy_score(y_true, y_pred):.4f}")
    logger.info("bal_acc    %.4f", balanced_accuracy_score(y_true, y_pred))
    logger.info("macro F1   %.4f",
               f1_score(y_true, y_pred, average="macro", labels=region_ids, zero_division=0))
    return out

def ensemble_predictions(predictions_list, model_path_list):
    """Majority-vote ensemble over per-model prediction frames.

    Each frame comes from predict_from_one_model: one probability column per
    region acronym, plus pred_id / pred_acronym.

    Returns a frame indexed by the channels every model predicted, with:
    pred_id, pred_acronym  region the most models voted for
    agreement              fraction of models that voted for it (0-1)
    mean_prob              mean probability assigned to it across models
    n_models               number of models in the ensemble
    """
    manifests = [json.loads((p / "ephysatlas_model.json").read_text()) for p in model_path_list]
    region_ids = np.asarray(manifests[0]["labels"]["ids"])
    acronyms   = np.asarray(manifests[0]["labels"]["acronyms"])
    for p, man in zip(model_path_list[1:], manifests[1:]):
        assert man["labels"]["acronyms"] == manifests[0]["labels"]["acronyms"], \
            f"label space of {p.name} differs from {model_path_list[0].name}"

    # Models may drop different channels, so ensemble only where all of them predicted.
    idx = predictions_list[0].index
    for p in predictions_list[1:]:
        idx = idx.intersection(p.index)
    n_lost = max(len(p) for p in predictions_list) - len(idx)
    if n_lost:
        logger.warning("Ensembling on %d channels common to all %d models (%d dropped)",
                        len(idx), len(predictions_list), n_lost)

    P = np.stack([p.loc[idx, acronyms].to_numpy(dtype=float) for p in predictions_list])
    votes = P.argmax(-1)                                              # (n_models, n_chan)
    counts = (votes[:, :, None] == np.arange(len(acronyms))).sum(0)   # (n_chan, n_cls)
    mean_probs = P.mean(0)                                            # (n_chan, n_cls)

    # Votes decide. mean_prob is in [0, 1] so 0.5 * it can never outweigh a whole
    # vote -- it only breaks ties between regions with equal vote counts.
    win = (counts + 0.5 * mean_probs).argmax(1)
    rows = np.arange(len(idx))

    return pd.DataFrame({
        "pred_id":      region_ids[win],
        "pred_acronym": acronyms[win],
        "agreement":    counts[rows, win] / len(predictions_list),
        "mean_prob":    mean_probs[rows, win],
        "n_models":     len(predictions_list),
        "soft_pred_id": region_ids[mean_probs.argmax(1)],
    }, index=idx)



# %%
if __name__ == "__main__":
    model_path = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/outputs")
    features_path = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/ea_active/2026_W37/agg_full")
    test_pids = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/splits_dir/test.txt")
    df_features = read_features_from_disk(features_path)
    df_features = df_features[df_features.index.get_level_values(0).isin(pd.read_csv(test_pids, header=None)[0].values)]
    # df_features.shape
    # %%
    OUTPUTS = Path("/home/pranavrai/Work/int-brain-lab/projects/Hans_model/data/outputs")
    model_path_list = sorted(p for p in OUTPUTS.glob("SEED*") if p.is_dir())
    predictions_list = []
    for model_path in model_path_list:
        predictions_list.append(predict_from_one_model(model_path, df_features))

    ens = ensemble_predictions(predictions_list, model_path_list)

    man0 = json.loads((model_path_list[0] / "ephysatlas_model.json").read_text())
    mapping = man0["mapping"]
    region_ids = np.asarray(man0["labels"]["ids"])

    y_true = df_features.loc[ens.index, f"{mapping}_id"].to_numpy(dtype=int)
    y_pred = ens["pred_id"].to_numpy(dtype=int)

    logger.info("ensemble (%d models) on %d channels", ens["n_models"].iloc[0], len(ens))
    logger.info("  accuracy   %.4f", accuracy_score(y_true, y_pred))
    logger.info("  soft-vote accuracy %.4f",
                  accuracy_score(y_true, ens["soft_pred_id"].to_numpy(dtype=int)))
    logger.info("  bal_acc    %.4f", balanced_accuracy_score(y_true, y_pred))
    logger.info("  macro F1   %.4f",
                f1_score(y_true, y_pred, average="macro", labels=region_ids, zero_division=0))
    logger.info("  mean agreement %.3f  (unanimous on %.1f%% of channels)",
                ens["agreement"].mean(), 100 * (ens["agreement"] == 1.0).mean())    


# %%