import argparse
from spike_ephys.classifier.predictor import Predictor


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run Predictor with adjustable hparams"
    )

    parser.add_argument("--data_version", type=str, default="2025_W27")
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--oversample", action="store_true")
    parser.add_argument("--reweight", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--tilt_correction", action="store_true")
    parser.add_argument("--mapping", type=str, default="Cosmos")
    parser.add_argument(
        "--parcellation_path",
        type=str,
        default="/projects/bdeu/hyu12/data/soft_boundaries/probe_localizer_greedy/parcellation_f1_0_6.json",
    )
    parser.add_argument(
        "--save_dir",
        type=str,
        default="/projects/bdeu/hyu12/data/ephys-atlas/all_insertions_cosmos_spontaneous",
    )
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument("--probe_geom", type=str, default="NP1")
    parser.add_argument("--add_depth", action="store_true")
    parser.add_argument("--drop_feature", type=str, default=None,
                        help="LOFO ablation: drop this feature from x_list after voltage_features_set sort.")
    parser.add_argument("--add_target", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter_data", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--laterality_correct", action="store_true")
    parser.add_argument("--laterality_copy", action="store_true")
    parser.add_argument("--add_synthetic_data", action="store_true")
    parser.add_argument("--n_synthetic_probes", type=int, default=5000)
    parser.add_argument(
        "--use_preset_split",
        action="store_true",
        help="Use preset train/val/test PID split instead of cross-validation",
    )
    parser.add_argument(
        "--split_dir",
        type=str,
        default="/projects/bdeu/hyu12/data/ephys-atlas/train_val_test_split",
        help="Directory containing train.txt, val.txt, test.txt PID lists",
    )
    parser.add_argument(
        "--tune_hyperparams",
        action="store_true",
        help="Enable Optuna hyperparameter tuning (requires --use_preset_split)",
    )
    parser.add_argument(
        "--n_optuna_trials",
        type=int,
        default=50,
        help="Number of Optuna trials for hyperparameter tuning",
    )
    parser.add_argument(
        "--model_type",
        type=str,
        default="xgboost",
        choices=["xgboost", "nn", "transformer"],
        help="Classifier type: 'xgboost', 'nn' (MLP), or 'transformer'",
    )
    parser.add_argument("--hidden_dims", type=int, nargs="+", default=[512, 256, 128],
                        help="NN hidden layer dimensions")
    parser.add_argument("--dropout", type=float, default=0.3, help="NN dropout rate")
    parser.add_argument("--d_model", type=int, default=128, help="Transformer model dim")
    parser.add_argument("--n_heads", type=int, default=4, help="Transformer attention heads")
    parser.add_argument("--n_transformer_layers", type=int, default=4, help="Transformer encoder layers")
    parser.add_argument("--probe_batch_size", type=int, default=8, help="Probes per batch (transformer)")
    parser.add_argument("--nn_lr", type=float, default=1e-3, help="NN learning rate")
    parser.add_argument("--nn_epochs", type=int, default=200, help="NN max epochs")
    parser.add_argument("--nn_patience", type=int, default=20, help="NN early stopping patience")
    parser.add_argument("--nn_batch_size", type=int, default=512, help="NN batch size")
    parser.add_argument("--nn_weight_decay", type=float, default=1e-4, help="NN weight decay")
    parser.add_argument("--temperature", type=float, default=1.0,
                        help="Temperature for NN softmax (T>1 softens probabilities)")
    parser.add_argument("--hierarchy_weight", type=float, default=0.0,
                        help="Weight for coarse-level CE in hierarchical loss (0 = disabled)")
    parser.add_argument("--coarse_mapping", type=str, default="Cosmos",
                        help="Coarse parcellation for hierarchical loss")
    parser.add_argument("--use_soft_labels", action="store_true",
                        help="Use atlas location-queried soft assignment as training labels")
    parser.add_argument("--merfish_weight", type=float, default=0.0,
                        help="Weight for MERFISH cell-type KL loss (0 = disabled)")
    parser.add_argument("--merfish_level", type=str, default="class",
                        choices=["class", "subclass", "neurotransmitter"],
                        help="MERFISH taxonomy level for cell-type head")
    parser.add_argument("--merfish_only", action="store_true",
                        help="Train with MERFISH KL loss only (no region CE loss)")
    parser.add_argument("--no_ct_weighting", action="store_true",
                        help="Disable per-cell-type and per-region weights in MERFISH loss"
                             " (uses plain unweighted KL).")
    # XGBoost hparams (defaults: None -> use XGBClassifier defaults)
    parser.add_argument("--xgb_max_depth", type=int, default=None)
    parser.add_argument("--xgb_learning_rate", type=float, default=None)
    parser.add_argument("--xgb_subsample", type=float, default=None)
    parser.add_argument("--xgb_colsample_bytree", type=float, default=None)
    parser.add_argument("--xgb_n_estimators", type=int, default=None)

    return parser.parse_args()


def main():
    args = parse_args()
    hparams = vars(args)
    predictor = Predictor(hparams)
    predictor.fit()


if __name__ == "__main__":
    main()
