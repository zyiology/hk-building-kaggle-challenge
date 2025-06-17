"""
Orchestration script for XGBoost-based cooling load forecasting for the specified Building.
"""

import argparse
import os
import pandas as pd
import numpy as np
import logging

from src.xgboost import data_preprocessing, feature_engineering, modeling, evaluation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("xgboost_training.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

DATA_TO_LOAD = "data/cooling_load_calculated/Building_B_summary_table.csv"


def main(config):
    # 1. Data Loading & Preprocessing
    logger.info("[1/7] Loading and preprocessing data...")
    df = data_preprocessing.preprocess_data_building(DATA_TO_LOAD)

    # save preprocessed data
    preprocessed_path = os.path.join(
        "results/xgboost/", "preprocessed_building_a_data.csv"
    )
    os.makedirs(os.path.dirname(preprocessed_path), exist_ok=True)
    df.to_csv(preprocessed_path, index=True)
    logger.info(f"Preprocessed data saved to {preprocessed_path}")

    # 2. Feature Engineering
    logger.info("[2/7] Engineering features...")
    df_feat = feature_engineering.engineer_features(df)

    # 3. Train/Test Split
    logger.info("[3/7] Splitting data into train/test...")
    # Use all data up to 2024-11-31 for training, Dec 2024 for test
    train_df = df_feat[df_feat.index < "2024-12-01 00:00:00"]
    test_df = df_feat[
        (df_feat.index >= "2024-12-01 00:00:00")
        & (df_feat.index < "2025-01-01 00:00:00")
    ]

    # Drop rows with NaNs (from lags/rolling)
    train_df = train_df.dropna()
    test_df = test_df.dropna()

    # 4. Prepare Features/Targets
    logger.info("[4/7] Preparing features and targets...")
    target_col = "total_cooling_load"
    feature_cols = [col for col in train_df.columns if col != target_col]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # Note: We don't need X_test and y_test since we'll use walk-forward prediction

    # 5. Cross-validation & Hyperparameter Tuning
    logger.info("[5/7] Running cross-validation and hyperparameter tuning...")
    from sklearn.model_selection import TimeSeriesSplit

    param_grid = config.get(
        "param_grid",
        {
            "max_depth": [3, 5],
            "eta": [0.1, 0.05],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        },
    )
    default_params = config.get(
        "default_params",
        {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "seed": 42,
            "tree_method": "hist",
        },
    )
    tscv = TimeSeriesSplit(n_splits=5, test_size=7 * 24)  # 1 week per fold
    best_params, results_df = modeling.tune_hyperparameters_xgboost(
        X_train, y_train, param_grid, tscv, default_params
    )
    logger.info("Best hyperparameters:", best_params)
    logger.info(results_df.head())

    if best_params is None:
        logger.info("No valid hyperparameters found; exiting.")
        return

    # 6. Retrain on Full Training Data
    logger.info(
        "[6/7] Training final model on full training data with early stopping..."
    )
    import xgboost as xgb

    # Split a validation set from the end of the training data (e.g., last 14 days)
    val_days = config.get("final_val_days", 14)
    val_hours = val_days * 24
    X_train_final = X_train.iloc[:-val_hours]
    y_train_final = y_train.iloc[:-val_hours]
    X_val_final = X_train.iloc[-val_hours:]
    y_val_final = y_train.iloc[-val_hours:]

    dtrain_final = xgb.DMatrix(
        X_train_final, label=y_train_final, enable_categorical=True
    )
    dval_final = xgb.DMatrix(X_val_final, label=y_val_final, enable_categorical=True)

    final_model = xgb.train(
        {**default_params, **best_params},
        dtrain_final,
        num_boost_round=1000,
        evals=[(dtrain_final, "train"), (dval_final, "valid")],
        early_stopping_rounds=50,
        verbose_eval=100,
    )
    # Save model
    os.makedirs(config.get("model_dir", "results/xgboost/"), exist_ok=True)
    model_path = os.path.join(
        config.get("model_dir", "results/xgboost/"), "building_a_xgb_model.json"
    )
    final_model.save_model(model_path)
    logger.info(f"Model saved to {model_path}")

    # save training df
    train_df_path = os.path.join(
        config.get("output_dir", "results/xgboost/"), "train_data.csv"
    )
    X_train_final.to_csv(
        train_df_path, index=True
    )  # 7. Predict on Test Set & Evaluate (walk-forward, leakage-free)
    logger.info(
        "[7/7] Predicting on test set (walk-forward, no leakage) and evaluating..."
    )

    # Improved walk-forward prediction approach
    # Initialize with historical data up to test start (already feature-engineered)
    buffer_size = (
        200  # Keep last 200 hours for lag/rolling features (covers 168h + buffer)
    )
    history_end_idx = df_feat.index < "2024-12-01 00:00:00"

    # Get the last buffer_size rows before test period for initial history
    history_feat = df_feat[history_end_idx].tail(buffer_size).copy()

    walk_forward_preds = []
    walk_forward_times = []
    test_times = pd.date_range(
        start="2024-12-01 00:00:00", end="2024-12-31 23:00:00", freq="H"
    )

    logger.info(f"Starting walk-forward prediction for {len(test_times)} time steps")

    for i, ts in enumerate(test_times):
        if i % 168 == 0:  # Log progress every week
            logger.info(
                f"Walk-forward progress: {i}/{len(test_times)} ({100 * i / len(test_times):.1f}%)"
            )

        # Get exogenous features (weather, time, holidays) for current timestamp
        if ts not in df.index:
            logger.warning(f"Timestamp {ts} not found in original data. Skipping.")
            continue

        # Get the current row with exogenous features, set target to NaN initially
        current_row = df.loc[[ts]].copy()
        current_row[target_col] = np.nan

        # Add current row to history buffer
        history_buffer = pd.concat([history_feat, current_row])

        # Keep only the most recent buffer_size + 1 rows (including current)
        if len(history_buffer) > buffer_size + 1:
            history_buffer = history_buffer.tail(buffer_size + 1)

        # Re-run feature engineering on the buffer
        # This is efficient since we're only processing ~200 rows instead of entire history
        try:
            buffer_feat = feature_engineering.engineer_features(
                history_buffer
            )  # Get features for current timestamp
            if ts not in buffer_feat.index:
                logger.warning(
                    f"Features not available for {ts} after engineering. Skipping."
                )
                continue

            # Extract features for current timestamp as a DataFrame with one row
            X_curr = buffer_feat[feature_cols].loc[[ts]]

            # Check for NaNs in features (could happen from lags at the very beginning)
            if X_curr.isnull().any().any():
                logger.warning(f"NaN values found in features for {ts}. Skipping.")
                continue

            # Make prediction
            dcurr = xgb.DMatrix(X_curr, enable_categorical=True)
            y_pred_curr = final_model.predict(dcurr)[0]

            # Ensure non-negative prediction (business rule)
            if y_pred_curr < 0:
                y_pred_curr = 0

            walk_forward_preds.append(y_pred_curr)
            walk_forward_times.append(ts)

            # Update the current row with prediction and add to history for next iteration
            current_row[target_col] = y_pred_curr
            history_feat = pd.concat([history_feat, current_row])

            # Keep history_feat manageable size
            if len(history_feat) > buffer_size:
                history_feat = history_feat.tail(buffer_size)

        except Exception as e:
            logger.error(f"Error processing timestamp {ts}: {str(e)}")
    logger.info(
        f"Walk-forward prediction completed. Generated {len(walk_forward_preds)} predictions."
    )

    # Evaluate if ground truth available
    try:
        if target_col in df_feat.columns and len(walk_forward_times) > 0:
            # Get ground truth values for the predicted timestamps
            available_times = [t for t in walk_forward_times if t in df_feat.index]
            if len(available_times) > 0:
                y_test_seq = df_feat.loc[available_times, target_col]
                # Only evaluate on timestamps where we have both predictions and ground truth
                pred_indices = [
                    i for i, t in enumerate(walk_forward_times) if t in available_times
                ]
                y_pred_seq = [walk_forward_preds[i] for i in pred_indices]

                if len(y_test_seq) == len(y_pred_seq) and len(y_test_seq) > 0:
                    nrmse_score = evaluation.evaluate_and_log(
                        y_test_seq, y_pred_seq, log_path=None, prefix="test_walkforward"
                    )
                    logger.info(
                        f"Walk-forward Test NRMSE: {nrmse_score:.5f} (evaluated on {len(y_test_seq)} samples)"
                    )
                else:
                    logger.info(
                        "Length mismatch between predictions and ground truth; skipping NRMSE calculation."
                    )
            else:
                logger.info("No ground truth timestamps available for evaluation.")
        else:
            logger.info(
                "Target column not available in df_feat; skipping walk-forward test NRMSE."
            )
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        logger.info("Skipping walk-forward test NRMSE calculation due to error.")

    # Save walk-forward predictions
    pred_df = pd.DataFrame(
        {
            "building_id": [
                f"BuildingA_{i + 1}" for i in range(len(walk_forward_preds))
            ],
            "prediction_time": walk_forward_times,
            "predicted_load": walk_forward_preds,
        }
    )
    pred_path = os.path.join(
        config.get("output_dir", "results/xgboost/"), "test_predictions.csv"
    )
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"Walk-forward test predictions saved to {pred_path}")

    # Visualization: plot train, test, and predictions
    try:
        evaluation.plot_train_test_predictions(
            full_df=df_feat,
            train_idx=train_df.index,
            test_idx=walk_forward_times,
            y_pred=walk_forward_preds,
            target_col=target_col,
            pred_label="Prediction (Walk-forward)",
            title="Building Cooling Load: Train/Test/Prediction",
            save_path=os.path.join(
                config.get("output_dir", "results/xgboost/"), "train_test_pred_plot.png"
            ),
        )
    except Exception as e:
        logger.info(f"Plotting failed: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train XGBoost model for Building cooling load prediction."
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config file (YAML/JSON), optional.",
    )
    args = parser.parse_args()
    config = {}
    if args.config:
        if args.config.endswith(".yaml") or args.config.endswith(".yml"):
            import yaml

            with open(args.config, "r") as f:
                config = yaml.safe_load(f)
        elif args.config.endswith(".json"):
            import json

            with open(args.config, "r") as f:
                config = json.load(f)

    main(config)
