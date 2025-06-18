import argparse
import logging
import os
from src.xgboost.train_pooled import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and predict with pooled XGBoost model for building cooling load."
    )

    parser.add_argument(
        "--random_seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--eta", type=float, default=0.05, help="Learning rate for XGBoost."
    )
    parser.add_argument(
        "--max_depth", type=int, default=5, help="Max depth for XGBoost trees."
    )
    parser.add_argument(
        "--subsample",
        type=float,
        default=0.8,
        help="Subsample ratio of the training instance.",
    )
    parser.add_argument(
        "--colsample_bytree",
        type=float,
        default=0.8,
        help="Subsample ratio of columns when constructing each tree.",
    )

    parser.add_argument(
        "--num_boost_round_train",
        type=int,
        default=1000,
        help="Number of boosting rounds for base model training.",
    )
    parser.add_argument(
        "--early_stopping_rounds_train",
        type=int,
        default=50,
        help="Early stopping rounds for base model training.",
    )
    parser.add_argument(
        "--tune",
        type=bool,
        default=True,
        help="Whether to perform hyperparameter tuning for the base model.",
    )

    parser.add_argument(
        "--tune_splits",
        type=int,
        default=5,
        help="Number of splits for time series cross-validation during tuning.",
    )

    parser.add_argument(
        "--tune_val_days",
        type=int,
        default=7,
        help="Number of days to use for validation during tuning.",
    )

    parser.add_argument(
        "--num_boost_round_ft",
        type=int,
        default=200,
        help="Number of boosting rounds for fine-tuning.",
    )
    parser.add_argument(
        "--early_stopping_rounds_ft",
        type=int,
        default=20,
        help="Early stopping rounds for fine-tuning.",
    )
    parser.add_argument(
        "--ft_eta_multiplier",
        type=float,
        default=0.1,
        help="Multiplier for base learning rate during fine-tuning (e.g., 0.1 for 10x smaller).",
    )

    parser.add_argument(
        "--skip_processing",
        type=bool,
        default=False,
        help="directly produce submission file from previous predictions",
    )

    args = parser.parse_args()

    MODEL_DIR = "results/xgboost_pooled/"
    os.makedirs(MODEL_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(MODEL_DIR, "xgboost_training_pooled.log")),
            logging.StreamHandler(),
        ],
        force=True,
    )
    logger = logging.getLogger("train_xgboost_pooled")

    main(args)
