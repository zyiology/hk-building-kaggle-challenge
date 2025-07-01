import argparse
import logging
import os

from src.xgboost.train_pooled import main as main_xgboost
from src.xgboost.train_pooled_residuals import main as main_xgboost_residuals
from src.lightgbm.train_pooled import main as main_lightgbm
from datetime import datetime

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and predict with pooled XGBoost or LightGBM model for building cooling load."
    )

    # General arguments
    parser.add_argument(
        "--model_type",
        type=str,
        default="xgboost_residuals",
        choices=["xgboost", "lightgbm", "xgboost_residuals"],
        help="Type of model to train (xgboost or lightgbm or xgboost_residuals).",
    )
    parser.add_argument(
        "--random_seed", type=int, default=42, help="Random seed for reproducibility."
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
        "--skip_processing",
        type=bool,
        default=False,
        help="Directly produce submission file from previous predictions.",
    )

    # XGBoost specific arguments (also used as fallback for some LightGBM args if not specified)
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
        help="Subsample ratio of the training instance (XGBoost and LightGBM).",
    )
    parser.add_argument(
        "--colsample_bytree",
        type=float,
        default=0.8,
        help="Subsample ratio of columns when constructing each tree (XGBoost and LightGBM).",
    )
    parser.add_argument(
        "--num_boost_round_train",
        type=int,
        default=1000,
        help="Number of boosting rounds for base model training (XGBoost's n_estimators).",
    )
    # --early_stopping_rounds_train is not explicitly here, assumed to be handled by modeling.py defaults if needed for tuning

    # Fine-tuning arguments (shared concept, specific values might differ)
    parser.add_argument(
        "--num_boost_round_ft",  # For XGBoost
        type=int,
        default=200,
        help="Number of boosting rounds for fine-tuning.",
    )
    parser.add_argument(
        "--early_stopping_rounds_ft",  # For XGBoost
        type=int,
        default=20,
        help="Early stopping rounds for fine-tuning.",
    )
    parser.add_argument(
        "--ft_eta_multiplier",  # For XGBoost
        type=float,
        default=0.1,
        help="Multiplier for base learning rate during XGBoost fine-tuning.",
    )

    # LightGBM specific arguments
    parser.add_argument(
        "--lgb_learning_rate",
        type=float,
        default=0.05,
        help="Learning rate for LightGBM.",
    )
    parser.add_argument(
        "--lgb_n_estimators",
        type=int,
        default=1000,
        help="Number of estimators for LightGBM (num_boost_round).",
    )
    parser.add_argument(
        "--lgb_max_depth",
        type=int,
        default=-1,
        help="Max depth for LightGBM trees (-1 for no limit).",
    )
    parser.add_argument(
        "--lgb_num_leaves",
        type=int,
        default=31,
        help="Number of leaves for LightGBM trees.",
    )
    # Using common --subsample and --colsample_bytree for LightGBM as well (maps to bagging_fraction and feature_fraction)
    parser.add_argument(
        "--lgb_reg_alpha",
        type=float,
        default=0.0,
        help="L1 regularization term on weights for LightGBM.",
    )
    parser.add_argument(
        "--lgb_reg_lambda",
        type=float,
        default=0.0,
        help="L2 regularization term on weights for LightGBM.",
    )
    parser.add_argument(
        "--lgb_ft_learning_rate_multiplier",
        type=float,
        default=0.1,
        help="Multiplier for base learning rate during LightGBM fine-tuning.",
    )
    parser.add_argument(
        "--lgb_num_boost_round_ft",
        type=int,
        default=200,
        help="Number of boosting rounds (n_estimators) for LightGBM fine-tuning.",
    )
    parser.add_argument(
        "--lgb_early_stopping_rounds_ft",
        type=int,
        default=20,
        help="Early stopping rounds for LightGBM fine-tuning.",
    )

    args = parser.parse_args()

    # Determine MODEL_DIR and log file name based on model_type
    if args.model_type == "xgboost":
        MODEL_DIR = "results/xgboost_pooled/"
        log_file_name = (
            f"xgboost_training_pooled_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
        )
    elif args.model_type == "lightgbm":
        MODEL_DIR = "results/lightgbm_pooled/"
        log_file_name = "lightgbm_training_pooled.log"
    elif args.model_type == "xgboost_residuals":
        MODEL_DIR = "results/xgboost_pooled_residuals/"
        log_file_name = f"xgboost_training_pooled_residuals_{datetime.now().strftime('%Y%m%d-%H%M%S')}.log"
    else:
        # This case should be prevented by argparse choices, but as a safeguard:
        raise ValueError(f"Unsupported model_type: {args.model_type}")

    os.makedirs(MODEL_DIR, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(MODEL_DIR, log_file_name)),
            logging.StreamHandler(),
        ],
        force=True,  # Override any existing logger configurations
    )
    # Create a logger specific to the model type being trained
    logger = logging.getLogger(f"train_{args.model_type}_pooled")

    # Pass all parsed args to the main function in train_pooled
    # train_pooled.py will then select which args to use based on args.model_type
    if args.model_type == "xgboost":
        main_xgboost(args)
    elif args.model_type == "lightgbm":
        main_lightgbm(args)
    elif args.model_type == "xgboost_residuals":
        main_xgboost_residuals(args)
    else:
        raise ValueError(f"Unsupported model_type: {args.model_type}")
