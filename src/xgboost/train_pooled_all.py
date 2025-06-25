"""
Orchestration script for XGBoost-based cooling load forecasting using data from ALL available buildings pooled together for training a single global model.
"""

import logging
import os
import xgboost as xgb
import numpy as np

import pandas as pd
# from sklearn.model_selection import TimeSeriesSplit

from src.xgboost import data_preprocessing, feature_engineering, modeling

# Define constants for data paths
BUILDING_A_DATA = "data/cooling_load_calculated/Building_A_summary_table.csv"
BUILDING_B_DATA = "data/cooling_load_calculated/Building_B_summary_table.csv"
BUILDING_C_DATA = "data/cooling_load_calculated/Building_C_summary_table.csv"
BUILDING_D_DATA = "data/cooling_load_calculated/Building_D_summary_table.csv"

MODEL_DIR = "results/xgboost_pooled_all/"
GLOBAL_MODEL_PATH = os.path.join(MODEL_DIR, "global_model.json")
SUBMISSION_FILE_PATH = "test.csv"  # Deliverable
ALL_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "all_buildings_predictions.csv")


TARGET_COL = "total_cooling_load"

logger = logging.getLogger(__name__)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def predict_walk_forward(
    model,
    initial_df_raw,
    n_periods,
    building_id,
    feature_engineering_fn,
    target_col,
    feature_columns,
    weather_cols,
    holiday_col,
    building_id_target_dtype,  # Added to pass the dtype for 'building_id'
):
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods."
    )

    # find the last timestamp for which cooling_load is not NaN
    last_timestamp = initial_df_raw.index[-1]
    while pd.isna(initial_df_raw.loc[last_timestamp, target_col]):
        last_timestamp -= pd.Timedelta(hours=1)
        if last_timestamp < initial_df_raw.index[0]:
            raise ValueError(
                "No valid last timestamp found with non-NaN target_col. Exiting prediction."
            )

    logger.info(
        f"Last valid timestamp with non-NaN {target_col} for building {building_id} is {last_timestamp}."
    )

    # get the timestamp 200 hours before the last timestamp, to get the range to save history_df
    history_start_timestamp = last_timestamp - pd.Timedelta(hours=200)

    # history_df is the DataFrame we will use to generate features
    # should contain all rows up to the last timestamp
    history_df = initial_df_raw.loc[history_start_timestamp:last_timestamp].copy()
    if not isinstance(history_df.index, pd.DatetimeIndex):
        logger.warning(
            "initial_df_raw does not have a DatetimeIndex. Attempting conversion."
        )
        try:
            history_df.index = pd.to_datetime(history_df.index)
        except Exception as e:
            logger.error(f"Failed to convert index to DatetimeIndex: {e}")
            raise

    predictions_list = []

    # Pre-extract exogenous features for the prediction period
    future_exog = initial_df_raw.loc[
        last_timestamp + pd.Timedelta(hours=1) :, weather_cols + [holiday_col]
    ]

    for i in range(n_periods):
        if n_periods > 10 and i % (n_periods // 10) == 0:
            logger.info(
                f"Processing prediction {i + 1}/{n_periods} for building {building_id}."
            )

        current_prediction_timestamp = last_timestamp + pd.Timedelta(hours=i + 1)

        # Prepare a new row for the prediction timestamp
        new_row = pd.DataFrame(
            index=[current_prediction_timestamp], columns=history_df.columns
        )
        new_row[target_col] = np.nan
        # Fill exogenous features from initial_df_raw if available, else from future_exog
        for col in weather_cols:
            if (
                col in initial_df_raw.columns
                and current_prediction_timestamp in initial_df_raw.index
            ):
                new_row.loc[current_prediction_timestamp, col] = initial_df_raw.loc[
                    current_prediction_timestamp, col
                ]
            elif (
                col in future_exog.columns
                and current_prediction_timestamp in future_exog.index
            ):
                new_row.loc[current_prediction_timestamp, col] = future_exog.loc[
                    current_prediction_timestamp, col
                ]
        if (
            holiday_col in initial_df_raw.columns
            and current_prediction_timestamp in initial_df_raw.index
        ):
            new_row.loc[current_prediction_timestamp, holiday_col] = initial_df_raw.loc[
                current_prediction_timestamp, holiday_col
            ]
        elif (
            holiday_col in future_exog.columns
            and current_prediction_timestamp in future_exog.index
        ):
            new_row.loc[current_prediction_timestamp, holiday_col] = future_exog.loc[
                current_prediction_timestamp, holiday_col
            ]

        # Ensure new_row dtypes match history_df dtypes
        for col in new_row.columns:
            if col in history_df.columns:
                try:
                    # Use the dtype from history_df for this column
                    dtype = history_df[col].dtype
                    if str(dtype) == "category":
                        # For categorical, use astype with categories preserved
                        categories = (
                            history_df[col].cat.categories
                            if hasattr(history_df[col], "cat")
                            else None
                        )
                        new_row[col] = pd.Categorical(
                            new_row[col], categories=categories
                        )
                    else:
                        new_row[col] = new_row[col].astype(dtype)
                except Exception as e:
                    logger.warning(
                        f"Could not cast new_row column {col} to dtype {history_df[col].dtype}: {e}"
                    )

        # Concatenate history and new row for feature engineering
        history_plus_new = pd.concat([history_df, new_row])

        # Run feature engineering on the full history (including the new row)
        features_all = feature_engineering_fn(history_plus_new.copy())

        # Extract the last row (the one to predict)
        X_pred = features_all.iloc[[-1]].drop(target_col, errors="ignore")
        X_pred["building_id"] = building_id
        X_pred["building_id"] = X_pred["building_id"].astype("category")

        X_pred = X_pred.reindex(columns=feature_columns, fill_value=0)
        if "building_id" in X_pred.columns and building_id_target_dtype:
            if building_id_target_dtype.name != "category":
                X_pred["building_id"] = X_pred["building_id"].astype("category")

        if i == 0:
            logger.info(f"X_pred for first step:\n{X_pred.to_string()}")
            logger.info(f"X_pred dtypes:\n{X_pred.dtypes.to_dict()}")

        dpred = xgb.DMatrix(X_pred, enable_categorical=True)
        prediction = model.predict(dpred)
        prediction_value = prediction[0]

        predictions_list.append(
            {
                "building_id": building_id,
                "prediction_time": current_prediction_timestamp,
                "predicted_load": float(prediction_value),
            }
        )

        # Update history_df with the new prediction and exogenous features for next step
        history_df.loc[current_prediction_timestamp, target_col] = prediction_value
        for col in weather_cols:
            if col in new_row.columns:
                history_df.loc[current_prediction_timestamp, col] = new_row.loc[
                    current_prediction_timestamp, col
                ]
        if holiday_col in new_row.columns:
            history_df.loc[current_prediction_timestamp, holiday_col] = new_row.loc[
                current_prediction_timestamp, holiday_col
            ]

    logger.info(f"Finished walk-forward prediction for building {building_id}.")
    return predictions_list


def construct_submission_df_from_csv(predictions_csv_path):
    """
    Load predictions from CSV and construct formatted submission DataFrame.
    """
    df = pd.read_csv(predictions_csv_path, parse_dates=["prediction_time"])
    if df.empty:
        return pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        )
    df = df.sort_values(["building_id", "prediction_time"])
    # Filter per building and date windows
    df_filtered = df[
        (
            (
                (df["building_id"].isin(["A", "B"]))
                & (
                    (df["prediction_time"] >= "2025-01-01 00:00")
                    & (df["prediction_time"] <= "2025-01-30 23:00")
                )
            )
            | (
                (df["building_id"].isin(["C", "D"]))
                & (
                    (df["prediction_time"] >= "2024-06-01 00:00")
                    & (df["prediction_time"] <= "2024-06-30 23:00")
                )
            )
        )
    ].copy()
    # Assign incremental row numbers per building
    df_filtered["row_number"] = df_filtered.groupby("building_id").cumcount() + 1
    # Transform building_id to required format
    df_filtered["building_id"] = df_filtered.apply(
        lambda row: f"Building{row['building_id']}_{row['row_number']}", axis=1
    )
    df_filtered = df_filtered.drop("row_number", axis=1)

    # clip predicted_load to be non-negative
    df_filtered["predicted_load"] = df_filtered["predicted_load"].clip(lower=0)

    return df_filtered[["building_id", "prediction_time", "predicted_load"]]


def main(args):
    # This script implements a "pooled_all" strategy:
    # 1. Data from all available buildings (A, B, C, D) is combined.
    # 2. A single global XGBoost model is trained on this pooled dataset.
    # 3. Predictions for all buildings are made using this global model.
    # This differs from train_pooled.py, which trains a base model on A+B
    # and then fine-tunes for C and D separately.
    ensure_dir(MODEL_DIR)
    logger.info(f"Using model directory: {MODEL_DIR}")
    logger.info(f"Script arguments: {args}")

    logger.info("Phase 1: Data Preparation & Feature Engineering")
    df_a_raw, df_a_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_A_DATA
    )
    df_b_raw, df_b_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_B_DATA
    )
    df_c_raw, df_c_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_C_DATA
    )
    df_d_raw, df_d_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_D_DATA
    )

    # Add building_id
    df_a_with_data["building_id"] = "A"
    df_b_with_data["building_id"] = "B"
    df_c_with_data["building_id"] = "C"
    df_d_with_data["building_id"] = "D"

    # Engineer features separately to ensure target-derived features are building-specific
    logger.info("Engineering features for Building A...")
    df_a_eng = feature_engineering.engineer_features(df_a_with_data)

    logger.info("Engineering features for Building B...")
    df_b_eng = feature_engineering.engineer_features(df_b_with_data)

    logger.info("Engineering features for Building C...")
    df_c_eng = feature_engineering.engineer_features(df_c_with_data)
    df_c_eng["building_id"] = df_c_eng["building_id"].astype("category")

    logger.info("Engineering features for Building D...")
    df_d_eng = feature_engineering.engineer_features(df_d_with_data)
    df_d_eng["building_id"] = df_d_eng["building_id"].astype("category")

    # Combine A, B, C, and D after feature engineering
    df_all_eng = pd.concat([df_a_eng, df_b_eng, df_c_eng, df_d_eng], ignore_index=False)
    df_all_eng["building_id"] = df_all_eng["building_id"].astype("category")

    # --- Handle Missing Target Values ---
    # Now that features are engineered, we drop rows where the target is NaN before training.
    # This prevents the model from training on data points with unknown outcomes.

    logger.info(f"Initial rows in combined all-building data: {len(df_all_eng)}")
    df_all_eng.dropna(subset=[TARGET_COL], inplace=True)
    logger.info(
        f"Rows after dropping NaNs in target for all-building data: {len(df_all_eng)}"
    )

    logger.info("Data preparation and cleaning complete. Ready for model training.")

    y_all = df_all_eng[TARGET_COL]
    X_all = df_all_eng.drop(columns=[TARGET_COL])

    common_model_features = X_all.columns.tolist()

    logger.info("Phase 2: Global Model Training (All Buildings)")
    # Train on all data (no holdout/validation split)
    X_train_all = X_all.copy()
    y_train_all = y_all.copy()

    logger.info(
        f"Global model training data (All Buildings): X_train_all shape {X_train_all.shape}, y_train_all shape {y_train_all.shape}"
    )

    # tscv = TimeSeriesSplit(n_splits=args.tune_splits, test_size=args.tune_val_days * 24)

    building_id_dtype_for_pred = None
    if "building_id" in X_train_all.columns:
        if X_train_all["building_id"].dtype.name != "category":
            logger.warning(
                "'building_id' column in X_train_all is not categorical. XGBoost's enable_categorical might not work as expected for this feature."
            )
        else:
            building_id_dtype_for_pred = X_train_all["building_id"].dtype
    else:
        logger.warning("'building_id' column not found in X_train_all.")

    # base_params = {
    #     "objective": "reg:squarederror",
    #     "eval_metric": "rmse",
    #     "eta": args.eta,
    #     "max_depth": args.max_depth,
    #     "subsample": args.subsample,
    #     "colsample_bytree": args.colsample_bytree,
    #     "tree_method": "hist",
    #     "seed": args.random_seed,
    # }

    # The commented-out block below shows an example of default base_params that might be
    # controlled by command-line arguments if hyperparameter tuning is disabled.
    # Default base_params if not tuning or if tuning fails:
    # {
    #     "objective": "reg:squarederror",
    #     "eval_metric": "rmse",
    #     "eta": args.eta,
    #     "max_depth": args.max_depth,
    #     "subsample": args.subsample,
    #     "colsample_bytree": args.colsample_bytree,
    #     "tree_method": "hist",
    #     "seed": args.random_seed,
    # }

    # Further analysis ideas (e.g., related to COP) could be explored here.
    # coefficient of performance has minimum amount
    # maybe from there can back calculate the cooling load

    default_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": args.random_seed,
        "tree_method": "hist",
    }
    # param_grid = {
    #     "max_depth": [4, 5, 6, 7],
    #     "eta": [0.01, 0.03, 0.05, 0.1],
    #     "subsample": [0.7, 0.8, 0.9, 1.0],
    #     "colsample_bytree": [0.7, 0.8, 0.9],
    # }

    # param_grid = {
    #     "max_depth": [4, 5],
    #     "eta": [0.01, 0.05],
    #     "subsample": [0.7, 0.8],
    #     "colsample_bytree": [0.7, 0.8],
    # }

    param_grid = {
        "max_depth": [6],
        "eta": [0.05],
        "subsample": [0.9],
        "colsample_bytree": [0.7, 0.8],
        "alpha": [0.0, 0.1, 0.2],  # L1 regularization term
    }

    best_params, results_df = modeling.tune_hyperparameters_xgboost(
        X_train_all,
        y_train_all,
        param_grid=param_grid,
        # cv_splitter=tscv,
        cv_strategy="stratified",
        default_params=default_params,
        num_boost_round=args.num_boost_round_train,
        early_stopping_rounds=50,
    )

    logger.info("Hyperparameter tuning results:")
    logger.info(results_df)
    if best_params is not None:
        logger.info(f"Best parameters found: {best_params}")
    else:
        logger.warning("No best parameters found during tuning.")

    results_df.to_csv(os.path.join(MODEL_DIR, "tuning_results.csv"), index=False)
    if args.tune and best_params is not None:
        base_params = best_params
    else:
        logger.info(
            "No tuning performed or no best params found. Using default params."
        )
        base_params = {
            "objective": "reg:squarederror",
            "eval_metric": "rmse",
            "eta": args.eta,
            "max_depth": args.max_depth,
            "subsample": args.subsample,
            "colsample_bytree": args.colsample_bytree,
            "tree_method": "hist",
            "seed": args.random_seed,
        }
    logger.info(f"Using global model params: {base_params}")

    logger.info("Training full global model on ALL data (no holdout)...")
    # For final model, no early stopping, train on all data
    # The parameters `base_params` are used here, which are either the tuned best_params
    # or the default parameters if tuning was skipped or unsuccessful.
    global_model = modeling.train_xgboost_model_fold(
        X_train_all,
        y_train_all,
        None,  # No validation set
        None,  # No validation set
        params=base_params,
        num_boost_round=args.num_boost_round_train,
        early_stopping_rounds=0,  # Pass 0 to disable early stopping
        verbose_eval=100,
    )
    global_model.save_model(GLOBAL_MODEL_PATH)
    logger.info(f"Global model saved to {GLOBAL_MODEL_PATH}")

    # Get feature importance (using 'gain')
    importance_gain = global_model.get_score(importance_type="gain")
    importance_df_gain = pd.DataFrame(
        {
            "feature": list(importance_gain.keys()),
            "gain": list(importance_gain.values()),
        }
    ).sort_values("gain", ascending=False)

    logger.info("\nFeature Importance (Gain):")
    logger.info(f"\n{importance_df_gain.to_string()}")

    logger.info(
        "Phase 3: Fine-tuning models - This phase is removed for pooled_all strategy."
    )
    # Fine-tuning logic is removed as we are training a single global model.

    logger.info("Phase 4: Generating predictions using the global model")
    all_building_predictions = []

    weather_cols_for_ffill = list(
        feature_engineering.DEFAULT_WEATHER_COL_CONFIG.values()
    )
    holiday_col_for_ffill = "is_public_holiday"

    # Load the single global model for predictions
    final_global_model = xgb.Booster()
    final_global_model.load_model(GLOBAL_MODEL_PATH)

    logger.info("Generating predictions for Building A...")
    preds_a = predict_walk_forward(
        final_global_model,
        df_a_raw.copy(),
        30 * 24,
        "A",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
    )
    all_building_predictions.extend(preds_a)

    logger.info("Generating predictions for Building B...")
    # building b's data ends on 2024-12-21, so we need to predict 10 extra days
    # to match the 30-day prediction window
    preds_b = predict_walk_forward(
        final_global_model,
        df_b_raw.copy(),
        41 * 24,
        "B",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
    )
    all_building_predictions.extend(preds_b)

    logger.info("Generating predictions for Building C...")
    preds_c = predict_walk_forward(
        final_global_model,
        df_c_raw.copy(),
        30 * 24,
        "C",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
    )
    all_building_predictions.extend(preds_c)

    logger.info("Generating predictions for Building D...")
    preds_d = predict_walk_forward(
        final_global_model,
        df_d_raw.copy(),
        30 * 24,
        "D",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
    )
    all_building_predictions.extend(preds_d)

    predictions_df = pd.DataFrame(all_building_predictions)
    if not predictions_df.empty:
        predictions_df["prediction_time"] = pd.to_datetime(
            predictions_df["prediction_time"]
        )
        # The following commented block shows previous logic for transforming predictions
        # to submission format directly. It's now handled by construct_submission_df_from_csv.
        # ----------------------------------------------------------------------------------
        # # submission_df = predictions_df.copy()
        # # # Sort by building_id and prediction_time to ensure proper ordering
        # # submission_df = submission_df.sort_values(["building_id", "prediction_time"])
        # # # for building A and B, remove any rows that are before 2025-01-01 00:00 or after 2025-01-30 23:00
        # # # for building C and D, remove any rows that are before 2025-06-01 00:00 or after 2025-06-30 23:00
        # # submission_df = submission_df[
        # #     (
        # #         (
        # #             (submission_df["building_id"].isin(["A", "B"]))
        # #             & (
        # #                 (submission_df["prediction_time"] >= "2025-01-01 00:00")
        # #                 & (submission_df["prediction_time"] <= "2025-01-30 23:00")
        # #             )
        # #         )
        # #         | (
        # #             (submission_df["building_id"].isin(["C", "D"]))
        # #             & (
        # #                 (submission_df["prediction_time"] >= "2024-06-01 00:00")
        # #                 & (submission_df["prediction_time"] <= "2024-06-30 23:00")
        # #             )
        # #         )
        # #     )
        # # ]
        # # # check that there are 720 rows for each building
        # # for building in ["A", "B", "C", "D"]:
        # #     building_rows = submission_df[
        # #         submission_df["building_id"].str.startswith(building)
        # #     ]
        # #     if len(building_rows) != 720:
        # #         logger.warning(
        # #             f"Building {building} has {len(building_rows)} rows, expected 720."
        # #         )
        # #     else:
        # #         logger.info(
        # #             f"Building {building} has {len(building_rows)} rows as expected."
        # #         )
        # # # Transform building_id from 'A', 'B', 'C', 'D' to 'BuildingA_1', 'BuildingB_1', etc.
        # # # with incrementing indices for each timestamp within each building
        # # submission_df["row_number"] = (
        # #     submission_df.groupby("building_id").cumcount() + 1
        # # )
        # # submission_df["building_id"] = submission_df.apply(
        # #     lambda row: f"Building{row['building_id']}_{row['row_number']}", axis=1
        # # )
        # # # Drop the helper column
        # # submission_df = submission_df.drop("row_number", axis=1)
        # # submission_df.to_csv(
        # #     SUBMISSION_FILE_PATH,
        # #     index=False,
        # #     columns=["building_id", "prediction_time", "predicted_load"],
        # # )
        # # logger.info(f"Submission predictions for C & D saved to {SUBMISSION_FILE_PATH}")
        # ----------------------------------------------------------------------------------
        predictions_df.to_csv(ALL_PREDICTIONS_PATH, index=False)
        logger.info(
            f"All building predictions (A,B,C,D) saved to {ALL_PREDICTIONS_PATH}"
        )
        # Use helper to build submission DataFrame
        submission_df = construct_submission_df_from_csv(ALL_PREDICTIONS_PATH)
        if submission_df.empty:
            logger.warning(
                "No predictions were generated. Submission file will be empty."
            )
        submission_df.to_csv(
            SUBMISSION_FILE_PATH,
            index=False,
        )
        logger.info(f"Submission file saved to {SUBMISSION_FILE_PATH}")
        predictions_df.to_csv(
            ALL_PREDICTIONS_PATH, index=False
        )  # retain saving of all predictions
    else:
        logger.warning("No predictions were generated. Submission file will be empty.")
        # Create empty submission file as per format
        pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        ).to_csv(SUBMISSION_FILE_PATH, index=False)

    logger.info("Script finished successfully.")
