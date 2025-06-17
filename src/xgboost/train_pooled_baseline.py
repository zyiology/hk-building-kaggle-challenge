"""
Pooled XGBoost baseline script for Buildings A+B cooling load forecasting.
Mimics train.py structure but uses pooled data from A and B to evaluate if NRMSE improves.
"""

import argparse
import os
import pandas as pd
import numpy as np
import logging
import xgboost as xgb
import traceback

from src.xgboost import data_preprocessing, feature_engineering, modeling, evaluation

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("xgboost_pooled_baseline.log"),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

# Data paths
BUILDING_A_DATA = "data/cooling_load_calculated/Building_A_summary_table.csv"
BUILDING_B_DATA = "data/cooling_load_calculated/Building_B_summary_table.csv"


def load_and_engineer_pooled_data():
    """
    Load and engineer features for Buildings A and B, then pool them together.
    Similar to train_pooled.py but focused on A+B only.
    """
    logger.info("Loading and preprocessing data for Buildings A and B...")

    # Load raw data
    df_a_raw, df_a_data = data_preprocessing.preprocess_data_building(BUILDING_A_DATA)
    df_b_raw, df_b_data = data_preprocessing.preprocess_data_building(BUILDING_B_DATA)

    # Add building_id as categorical feature
    df_a_data["building_id"] = "A"
    df_b_data["building_id"] = "B"
    df_a_data["building_id"] = df_a_data["building_id"].astype("category")
    df_b_data["building_id"] = df_b_data["building_id"].astype("category")

    # Apply feature engineering separately (building-specific lags/rolling)
    df_a_feat = feature_engineering.engineer_features(df_a_data.copy())
    df_b_feat = feature_engineering.engineer_features(df_b_data.copy())

    # Ensure same columns before concatenation
    common_cols = sorted(set(df_a_feat.columns) & set(df_b_feat.columns))
    df_a_feat = df_a_feat[common_cols]
    df_b_feat = df_b_feat[common_cols]

    # Concatenate A and B data
    df_pooled = pd.concat([df_a_feat, df_b_feat], axis=0).sort_index()
    df_pooled["building_id"] = df_pooled["building_id"].astype("category")

    logger.info(f"Pooled data shape: {df_pooled.shape}")
    logger.info(f"Building distribution: {df_pooled['building_id'].value_counts()}")

    return df_pooled, df_a_data, df_b_data


def main(config):
    # 1. Data Loading & Preprocessing (Pooled)
    logger.info("[1/7] Loading and preprocessing pooled data (A+B)...")
    df_feat, df_a_raw, df_b_raw = load_and_engineer_pooled_data()

    # Save preprocessed pooled data
    preprocessed_path = os.path.join(
        "results/xgboost_pooled/", "preprocessed_pooled_ab_data.csv"
    )
    os.makedirs(os.path.dirname(preprocessed_path), exist_ok=True)
    df_feat.to_csv(preprocessed_path, index=True)
    logger.info(f"Preprocessed pooled data saved to {preprocessed_path}")

    # 2. Train/Test Split (same as train.py)
    logger.info("[2/7] Splitting pooled data into train/test...")
    # Use all data up to 2024-11-30 for training, Dec 2024 for test
    train_df = df_feat[df_feat.index < "2024-12-01 00:00:00"]
    test_df = df_feat[
        (df_feat.index >= "2024-12-01 00:00:00")
        & (df_feat.index < "2025-01-01 00:00:00")
    ]

    # Drop rows with NaNs (from lags/rolling)
    train_df = train_df.dropna()
    test_df = test_df.dropna()

    logger.info(f"Train data shape: {train_df.shape}")
    logger.info(f"Test data shape: {test_df.shape}")

    # 3. Prepare Features/Targets
    logger.info("[3/7] Preparing features and targets...")
    target_col = "total_cooling_load"
    feature_cols = [col for col in train_df.columns if col != target_col]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]

    # 4. Cross-validation & Hyperparameter Tuning
    logger.info("[4/7] Running cross-validation and hyperparameter tuning...")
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
    logger.info(f"Best hyperparameters: {best_params}")
    logger.info(f"Tuning results:\n{results_df.head()}")

    if best_params is None:
        logger.warning("No valid hyperparameters found; using default params.")
        best_params = {}

    # 5. Retrain on Full Training Data
    logger.info("[5/7] Training final pooled model on full training data...")

    # Split a validation set from the end of the training data (last 14 days)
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
    os.makedirs(config.get("model_dir", "results/xgboost_pooled/"), exist_ok=True)
    model_path = os.path.join(
        config.get("model_dir", "results/xgboost_pooled/"), "pooled_ab_xgb_model.json"
    )
    final_model.save_model(model_path)
    logger.info(f"Pooled model saved to {model_path}")

    # 6. Walk-forward Prediction for Building A
    logger.info("[6/7] Walk-forward prediction for Building A...")

    # Initialize with Building A historical data - Fixed filtering logic
    buffer_size = 200
    # First filter by building ID, then by time
    building_a_data = df_feat[df_feat["building_id"] == "A"]
    history_feat_a = (
        building_a_data[building_a_data.index < "2024-12-01 00:00:00"]
        .tail(buffer_size)
        .copy()
    )

    walk_forward_preds_a = []
    walk_forward_times_a = []
    test_times_a = pd.date_range(
        start="2024-12-01 00:00:00", end="2024-12-31 23:00:00", freq="H"
    )

    logger.info(
        f"Starting walk-forward prediction for Building A: {len(test_times_a)} time steps"
    )

    for i, ts in enumerate(test_times_a):
        if i % 168 == 0:  # Log progress every week
            logger.info(
                f"Building A progress: {i}/{len(test_times_a)} ({100 * i / len(test_times_a):.1f}%)"
            )

        # Get exogenous features for current timestamp
        if ts not in df_a_raw.index:
            logger.warning(f"Timestamp {ts} not found in Building A data. Skipping.")
            continue

        # Get the current row with exogenous features, set target to NaN initially
        current_row = df_a_raw.loc[[ts]].copy()
        current_row[target_col] = np.nan

        # Add current row to history buffer (remove building_id first to avoid duplication)
        history_buffer = pd.concat(
            [history_feat_a.drop(columns=["building_id"], errors="ignore"), current_row]
        )

        # Keep only the most recent buffer_size + 1 rows
        if len(history_buffer) > buffer_size + 1:
            history_buffer = history_buffer.tail(buffer_size + 1)

        try:
            # Re-run feature engineering on the buffer
            buffer_feat = feature_engineering.engineer_features(history_buffer)

            if ts not in buffer_feat.index:
                logger.warning(
                    f"Features not available for {ts} after engineering. Skipping."
                )
                continue

            # Extract features for current timestamp
            X_curr = buffer_feat[feature_cols].loc[[ts]]

            # Add building_id
            X_curr["building_id"] = "A"
            X_curr["building_id"] = X_curr["building_id"].astype("category")

            # Check for NaNs in features
            if X_curr.isnull().any().any():
                logger.warning(f"NaN values found in features for {ts}. Skipping.")
                continue

            # Make prediction
            dcurr = xgb.DMatrix(X_curr, enable_categorical=True)
            y_pred_curr = final_model.predict(dcurr)[0]

            # Ensure non-negative prediction
            if y_pred_curr < 0:
                y_pred_curr = 0

            walk_forward_preds_a.append(y_pred_curr)
            walk_forward_times_a.append(ts)

            # Update history for next iteration
            current_row[target_col] = y_pred_curr
            # Create a row with all necessary features including building_id
            updated_row = current_row.copy()
            updated_row["building_id"] = "A"

            history_feat_a = pd.concat([history_feat_a, updated_row])

            # Keep history manageable
            if len(history_feat_a) > buffer_size:
                history_feat_a = history_feat_a.tail(buffer_size)

        except Exception as e:
            logger.error(
                f"Error processing timestamp {ts} for Building A: {traceback.format_exc()}"
            )
            raise e

    logger.info(
        f"Completed Building A predictions: {len(walk_forward_preds_a)} predictions"
    )

    # 7. Walk-forward Prediction for Building B
    logger.info("[7/7] Walk-forward prediction for Building B...")

    # Initialize with Building B historical data - Fixed filtering logic
    building_b_data = df_feat[df_feat["building_id"] == "B"]
    history_feat_b = (
        building_b_data[building_b_data.index < "2024-12-01 00:00:00"]
        .tail(buffer_size)
        .copy()
    )

    walk_forward_preds_b = []
    walk_forward_times_b = []
    test_times_b = pd.date_range(
        start="2024-12-01 00:00:00", end="2024-12-31 23:00:00", freq="H"
    )

    logger.info(
        f"Starting walk-forward prediction for Building B: {len(test_times_b)} time steps"
    )

    for i, ts in enumerate(test_times_b):
        if i % 168 == 0:
            logger.info(
                f"Building B progress: {i}/{len(test_times_b)} ({100 * i / len(test_times_b):.1f}%)"
            )

        if ts not in df_b_raw.index:
            logger.warning(f"Timestamp {ts} not found in Building B data. Skipping.")
            continue

        current_row = df_b_raw.loc[[ts]].copy()
        current_row[target_col] = np.nan

        history_buffer = pd.concat([history_feat_b, current_row])

        if len(history_buffer) > buffer_size + 1:
            history_buffer = history_buffer.tail(buffer_size + 1)

        try:
            buffer_feat = feature_engineering.engineer_features(history_buffer)

            if ts not in buffer_feat.index:
                logger.warning(
                    f"Features not available for {ts} after engineering. Skipping."
                )
                continue

            X_curr = buffer_feat[feature_cols].loc[[ts]]
            X_curr["building_id"] = "B"
            X_curr["building_id"] = X_curr["building_id"].astype("category")

            if X_curr.isnull().any().any():
                logger.warning(f"NaN values found in features for {ts}. Skipping.")
                continue

            dcurr = xgb.DMatrix(X_curr, enable_categorical=True)
            y_pred_curr = final_model.predict(dcurr)[0]

            if y_pred_curr < 0:
                y_pred_curr = 0

            walk_forward_preds_b.append(y_pred_curr)
            walk_forward_times_b.append(ts)

            current_row[target_col] = y_pred_curr
            updated_row = current_row.copy()
            updated_row["building_id"] = "B"

            history_feat_b = pd.concat([history_feat_b, updated_row])

            if len(history_feat_b) > buffer_size:
                history_feat_b = history_feat_b.tail(buffer_size)

        except Exception as e:
            logger.error(
                f"Error processing timestamp {ts} for Building B: {traceback.format_exc()}"
            )
            raise e

    logger.info(
        f"Completed Building B predictions: {len(walk_forward_preds_b)} predictions"
    )

    # Evaluate predictions
    logger.info("Evaluating pooled model predictions...")

    results = {}

    # Evaluate Building A
    if len(walk_forward_times_a) > 0:
        # Filter pooled data for Building A and get ground truth
        building_a_test_data = df_feat[df_feat["building_id"] == "A"]
        available_times_a = [
            t for t in walk_forward_times_a if t in building_a_test_data.index
        ]

        if available_times_a:
            y_test_a = building_a_test_data.loc[available_times_a, target_col]
            pred_indices_a = [
                i for i, t in enumerate(walk_forward_times_a) if t in available_times_a
            ]
            y_pred_a = [walk_forward_preds_a[i] for i in pred_indices_a]

            if len(y_test_a) == len(y_pred_a) and len(y_test_a) > 0:
                nrmse_a = evaluation.nrmse(y_test_a, y_pred_a)
                logger.info(
                    f"Building A NRMSE: {nrmse_a:.5f} (evaluated on {len(y_test_a)} samples)"
                )
                results["Building_A"] = nrmse_a

    # Evaluate Building B
    if len(walk_forward_times_b) > 0:
        building_b_test_data = df_feat[df_feat["building_id"] == "B"]
        available_times_b = [
            t for t in walk_forward_times_b if t in building_b_test_data.index
        ]

        if available_times_b:
            y_test_b = building_b_test_data.loc[available_times_b, target_col]
            pred_indices_b = [
                i for i, t in enumerate(walk_forward_times_b) if t in available_times_b
            ]
            y_pred_b = [walk_forward_preds_b[i] for i in pred_indices_b]

            if len(y_test_b) == len(y_pred_b) and len(y_test_b) > 0:
                nrmse_b = evaluation.nrmse(y_test_b, y_pred_b)
                logger.info(
                    f"Building B NRMSE: {nrmse_b:.5f} (evaluated on {len(y_test_b)} samples)"
                )
                results["Building_B"] = nrmse_b

    # Overall pooled NRMSE
    if results:
        avg_nrmse = np.mean(list(results.values()))
        logger.info(f"Average Pooled Model NRMSE (A+B): {avg_nrmse:.5f}")

    # Save predictions
    pred_list = []

    # Building A predictions
    for i, (time, pred) in enumerate(zip(walk_forward_times_a, walk_forward_preds_a)):
        pred_list.append(
            {
                "building_id": f"BuildingA_{i + 1}",
                "prediction_time": time,
                "predicted_load": pred,
            }
        )

    # Building B predictions
    for i, (time, pred) in enumerate(zip(walk_forward_times_b, walk_forward_preds_b)):
        pred_list.append(
            {
                "building_id": f"BuildingB_{i + 1}",
                "prediction_time": time,
                "predicted_load": pred,
            }
        )

    pred_df = pd.DataFrame(pred_list)
    pred_path = os.path.join(
        config.get("output_dir", "results/xgboost_pooled/"),
        "pooled_test_predictions.csv",
    )
    pred_df.to_csv(pred_path, index=False)
    logger.info(f"Pooled model predictions saved to {pred_path}")

    # Visualization
    try:
        # Plot for Building A
        if len(walk_forward_times_a) > 0:
            building_a_full = df_feat[df_feat["building_id"] == "A"]
            building_a_train = train_df[train_df["building_id"] == "A"]

            evaluation.plot_train_test_predictions(
                full_df=building_a_full,
                train_idx=building_a_train.index,
                test_idx=walk_forward_times_a,
                y_pred=walk_forward_preds_a,
                target_col=target_col,
                pred_label="Pooled Model Prediction",
                title="Building A Cooling Load: Train/Test/Prediction (Pooled Model)",
                save_path=os.path.join(
                    config.get("output_dir", "results/xgboost_pooled/"),
                    "train_test_pred_plot_A.png",
                ),
            )

        # Plot for Building B
        if len(walk_forward_times_b) > 0:
            building_b_full = df_feat[df_feat["building_id"] == "B"]
            building_b_train = train_df[train_df["building_id"] == "B"]

            evaluation.plot_train_test_predictions(
                full_df=building_b_full,
                train_idx=building_b_train.index,
                test_idx=walk_forward_times_b,
                y_pred=walk_forward_preds_b,
                target_col=target_col,
                pred_label="Pooled Model Prediction",
                title="Building B Cooling Load: Train/Test/Prediction (Pooled Model)",
                save_path=os.path.join(
                    config.get("output_dir", "results/xgboost_pooled/"),
                    "train_test_pred_plot_B.png",
                ),
            )
    except Exception as e:
        logger.warning(f"Plotting failed: {e}")

    logger.info("Pooled baseline script completed successfully!")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train pooled XGBoost model for Buildings A+B cooling load prediction."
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
