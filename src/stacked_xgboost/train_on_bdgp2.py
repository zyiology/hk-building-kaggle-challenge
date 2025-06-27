import argparse
import os
import pandas as pd
import logging
import xgboost as xgb
from sklearn.model_selection import train_test_split

from src.config import Config
from src.stacked_xgboost import (
    data_preprocessing_bdgp2,
    data_preprocessing_kaggle,
    utils,
)


from src.xgboost import feature_engineering
from src.xgboost import modeling

logger = logging.getLogger(__name__)


def _tune_and_train(
    X_train,
    y_train,
    param_grid,
    default_params,
    run_hyperparameter_tuning,
    xgb_model=None,
):
    """Helper function to tune hyperparameters and train an XGBoost model."""
    if run_hyperparameter_tuning:
        logger.info("Running cross-validation and hyperparameter tuning...")
        tuned_params, _, num_boost_round = modeling.tune_hyperparameters_xgboost(
            X_train,
            y_train,
            param_grid,
            cv_strategy="adaptive",
            default_params=default_params.copy(),
        )
        final_params = default_params.copy()
        if tuned_params:
            final_params.update(tuned_params)
        logger.info(f"Best hyperparameters after tuning: {final_params}")
    else:
        logger.info("Skipping hyperparameter tuning, using default parameters.")
        final_params = default_params.copy()
        # A default num_boost_round is needed if not tuning
        num_boost_round = 100  # Sensible default

    dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)

    logger.info("Training model...")
    model = xgb.train(
        final_params,
        dtrain,
        num_boost_round=num_boost_round,
        xgb_model=xgb_model,  # This will be None for the first training run
    )
    return model, final_params


def main(run_hyperparameter_tuning=True, training_mode="finetune"):
    logger.info(f"--- Starting XGBoost Training --- Mode: {training_mode} ---")

    # 1. Data Loading & Preprocessing
    logger.info("[1/5] Loading and preprocessing BDGP2 data...")
    try:
        # The preprocess_bdgp2_data function returns a DataFrame with DatetimeIndex
        # and 'unique_id' column.
        raw_bdgp2_df = data_preprocessing_bdgp2.preprocess_bdgp2_data()
        if raw_bdgp2_df.empty:
            logger.error(
                "Preprocessing of BDGP2 data resulted in an empty DataFrame. Exiting."
            )
            return
        utils.validate_columns(raw_bdgp2_df)
        utils.save_df_csv(raw_bdgp2_df, Config.BDGP2_PREPROCESSED_DATA_SAVE_PATH)
        logger.info(f"Preprocessed BDGP2 data shape: {raw_bdgp2_df.shape}")
        logger.info(f"Columns in preprocessed data: {raw_bdgp2_df.columns.tolist()}")

    except FileNotFoundError as e:
        logger.error(
            f"Data file not found during BDGP2 preprocessing: {e}. Ensure paths in Config and data_preprocessing_bdgp2.py are correct."
        )
        return
    except Exception as e:
        logger.error(f"Error during BDGP2 data preprocessing: {e}", exc_info=True)
        return

    logger.info("[2/5] Loading and preprocessing Kaggle data...")
    try:
        raw_kaggle_df = data_preprocessing_kaggle.load_all_buildings()
        if raw_kaggle_df is None:
            logger.error(
                "Kaggle data preprocessing returned None. Ensure Kaggle data files are present and correctly formatted."
            )
            return
        utils.validate_columns(raw_kaggle_df)
        utils.save_df_csv(raw_kaggle_df, Config.KAGGLE_PREPROCESSED_DATA_SAVE_PATH)
    except Exception as e:
        logger.error(f"Error during Kaggle data preprocessing: {e}", exc_info=True)
        return

    # join the two datasets
    common_cols = raw_kaggle_df.columns.intersection(raw_bdgp2_df.columns)

    kaggle_df = raw_kaggle_df[common_cols].copy()
    bdgp2_df = raw_bdgp2_df[common_cols].copy()

    # Define model parameters and hyperparameter grid
    default_params = {  # Default parameters, can be overridden by tuning
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
        "tree_method": "hist",  # Use hist for faster training with large datasets
    }
    # param_grid = {
    #     "max_depth": [5, 6, 7, 8],
    #     "eta": [0.03, 0.05, 0.1],
    #     "subsample": [0.7, 0.8, 0.9],
    #     "colsample_bytree": [0.7, 0.8, 0.9],
    #     # Add other parameters like 'lambda', 'alpha' if desired
    # }
    param_grid = {
        "max_depth": [5],
        "eta": [0.1],
        "subsample": [0.7],
        "colsample_bytree": [0.7, 0.8],
        # Add other parameters like 'lambda', 'alpha' if desired
    }

    final_model = None
    X_cols = []  # Define X_cols in the outer scope

    if training_mode == "finetune":
        logger.info("--- Running in finetune mode ---")
        # 1. Train on BDGP2
        logger.info("[3/5] Engineering features for BDGP2 data...")
        bdgp2_df_feat, _ = feature_engineering.engineer_features(bdgp2_df)
        bdgp2_df_feat_cleaned = bdgp2_df_feat.dropna()
        logger.info(
            f"BDGP2 data shape after feature engineering and NaN drop: {bdgp2_df_feat_cleaned.shape}"
        )
        if bdgp2_df_feat_cleaned.empty:
            logger.error("BDGP2 DataFrame is empty after cleaning. Cannot proceed.")
            return

        X_cols = [
            col for col in bdgp2_df_feat_cleaned.columns if col != Config.TARGET_COL
        ]
        bdgp2_X_train = bdgp2_df_feat_cleaned[X_cols]
        bdgp2_y_train = bdgp2_df_feat_cleaned[Config.TARGET_COL]

        logger.info("[4/5] Training initial model on BDGP2 data...")
        final_model, _ = _tune_and_train(
            bdgp2_X_train,
            bdgp2_y_train,
            param_grid,
            default_params,
            run_hyperparameter_tuning,
        )

        # 2. Fine-tune on Kaggle
        logger.info("[5/5] Continuing training on Kaggle data...")
        kaggle_df_feat, _ = feature_engineering.engineer_features(kaggle_df)
        kaggle_df_feat_cleaned = kaggle_df_feat.dropna()
        logger.info(
            f"Kaggle data shape after feature engineering and NaN drop: {kaggle_df_feat_cleaned.shape}"
        )
        if kaggle_df_feat_cleaned.empty:
            logger.error("Kaggle DataFrame is empty after cleaning. Cannot proceed.")
            return

        # Ensure columns are in the same order
        kaggle_X_train = kaggle_df_feat_cleaned[X_cols]
        kaggle_y_train = kaggle_df_feat_cleaned[Config.TARGET_COL]

        logger.info("Fine-tuning model on Kaggle data...")
        final_model, _ = _tune_and_train(
            kaggle_X_train,
            kaggle_y_train,
            param_grid,
            default_params,  # Use original defaults for tuning
            run_hyperparameter_tuning,
            xgb_model=final_model,  # Pass the trained model
        )

    elif training_mode == "combined":
        logger.info("--- Running in combined mode ---")
        logger.info("[3/4] Combining BDGP2 and Kaggle data...")
        combined_df = pd.concat([bdgp2_df, kaggle_df])
        logger.info(f"Combined data shape: {combined_df.shape}")

        logger.info("[4/4] Engineering features and training on combined data...")
        combined_df_feat, _ = feature_engineering.engineer_features(combined_df)
        combined_df_feat_cleaned = combined_df_feat.dropna()
        logger.info(
            f"Combined data shape after feature engineering and NaN drop: {combined_df_feat_cleaned.shape}"
        )

        if combined_df_feat_cleaned.empty:
            logger.error("Combined DataFrame is empty after cleaning. Cannot proceed.")
            return

        X_cols = [
            col for col in combined_df_feat_cleaned.columns if col != Config.TARGET_COL
        ]
        X_train = combined_df_feat_cleaned[X_cols]
        y_train = combined_df_feat_cleaned[Config.TARGET_COL]

        final_model, _ = _tune_and_train(
            X_train, y_train, param_grid, default_params, run_hyperparameter_tuning
        )

    # Save Model
    if final_model:
        logger.info("Saving the trained model...")
        model_path = Config.BDGP2_XGB_MODEL_FILEPATH
        model_path.parent.mkdir(parents=True, exist_ok=True)
        final_model.save_model(model_path)
        logger.info(f"Trained XGBoost model saved to: {model_path}")
    else:
        logger.error("No model was trained. Exiting without saving.")

    logger.info("--- XGBoost Training Finished ---")

    return raw_kaggle_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train XGBoost model on BDGP2 dataset, with options for fine-tuning or combined training."
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip hyperparameter tuning and use default parameters.",
    )
    parser.add_argument(
        "--training-mode",
        type=str,
        choices=["finetune", "combined"],
        default="finetune",
        help="Set the training mode: 'finetune' (train on BDGP2 then Kaggle) or 'combined' (train on merged data).",
    )
    args = parser.parse_args()

    main(run_hyperparameter_tuning=not args.no_tune, training_mode=args.training_mode)
