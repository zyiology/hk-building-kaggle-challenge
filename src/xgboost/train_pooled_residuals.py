"""
Orchestration script for XGBoost-based cooling load forecasting for the specified Building.

This script implements a hybrid forecasting approach:
1. It utilizes TimeGPT predictions as a baseline forecast.
2. It trains an XGBoost model to predict the *residuals* between the actual cooling load
   and the TimeGPT predictions (i.e., actual_load - timegpt_prediction).
3. The TimeGPT prediction itself is also included as a feature to the XGBoost model.
4. The final forecast is the sum of the XGBoost model's predicted residual and the
   TimeGPT prediction for the corresponding timestep.

The purpose of this approach is to leverage TimeGPT for capturing broader trends and
seasonality, while XGBoost focuses on modeling the remaining, potentially more complex,
patterns in the residuals.

Output paths for models and predictions are suffixed with '_residuals' to distinguish
them from the original direct forecasting script.
"""

import logging
import os
import xgboost as xgb
import numpy as np

import pandas as pd
# from sklearn.model_selection import TimeSeriesSplit

from src.xgboost import data_preprocessing, feature_engineering, modeling
from src.config import Config

# Define constants for data paths
BUILDING_A_DATA = "data/cooling_load_calculated/Building_A_summary_table.csv"
BUILDING_B_DATA = "data/cooling_load_calculated/Building_B_summary_table.csv"
BUILDING_C_DATA = "data/cooling_load_calculated/Building_C_summary_table.csv"
BUILDING_D_DATA = "data/cooling_load_calculated/Building_D_summary_table.csv"
BUILDING_X_DATA = "data/cooling_load_calculated/Building_X.csv"

TIMEGPT_A_DATA = "data/timegpt_cached/timegpt_features_building_A.csv"
TIMEGPT_B_DATA = "data/timegpt_cached/timegpt_features_building_B.csv"
TIMEGPT_C_DATA = "data/timegpt_cached/timegpt_features_building_C.csv"
TIMEGPT_D_DATA = "data/timegpt_cached/timegpt_features_building_D.csv"

# --- Paths for Residuals Model ---
MODEL_DIR_RESIDUALS = "results/xgboost_pooled_residuals/"
BASE_MODEL_PATH = os.path.join(MODEL_DIR_RESIDUALS, "base_model_residuals.json")
MODEL_C_FINETUNED_PATH = os.path.join(
    MODEL_DIR_RESIDUALS, "model_c_finetuned_residuals.json"
)
MODEL_D_FINETUNED_PATH = os.path.join(
    MODEL_DIR_RESIDUALS, "model_d_finetuned_residuals.json"
)
SUBMISSION_FILE_PATH = os.path.join(
    MODEL_DIR_RESIDUALS, "test_residuals.csv"
)  # Deliverable
ALL_PREDICTIONS_PATH = os.path.join(
    MODEL_DIR_RESIDUALS, "all_buildings_predictions_residuals.csv"
)
TUNING_RESULTS_PATH = os.path.join(MODEL_DIR_RESIDUALS, "tuning_results_residuals.csv")


# TARGET_COL = "total_cooling_load"

logger = logging.getLogger(__name__)


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)


def predict_walk_forward(
    model,
    initial_df_raw,
    n_periods,
    building_id,
    feature_columns,
    weather_cols,
    holiday_col,
    building_id_target_dtype,  # Added to pass the dtype for 'building_id'
    timegpt_df=None,
    timegpt_start_date=None,
):
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods."
    )

    # find the last timestamp for which cooling_load is not NaN
    last_timestamp = initial_df_raw.index[-1]
    while pd.isna(initial_df_raw.loc[last_timestamp, Config.TARGET_COL]):
        last_timestamp -= pd.Timedelta(hours=1)
        if last_timestamp < initial_df_raw.index[0]:
            raise ValueError(
                "No valid last timestamp found with non-NaN target_col. Exiting prediction."
            )

    # find the first timestamp for which cooling_load is not NaN
    first_timestamp = initial_df_raw.index[0]
    while pd.isna(initial_df_raw.loc[first_timestamp, Config.TARGET_COL]):
        first_timestamp += pd.Timedelta(hours=1)
        if first_timestamp > initial_df_raw.index[-1]:
            raise ValueError(
                "No valid first timestamp found with non-NaN target_col. Exiting prediction."
            )

    logger.info(
        f"Last valid timestamp with non-NaN {Config.TARGET_COL} for building {building_id} is {last_timestamp}."
    )

    # history_df is the DataFrame we will use to generate features
    # should contain all rows up to the last timestamp
    history_df = initial_df_raw.loc[first_timestamp:last_timestamp].copy()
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
        new_row[Config.TARGET_COL] = np.nan
        # Fill exogenous features from initial_df_raw if available
        if current_prediction_timestamp in initial_df_raw.index:
            for col in weather_cols:
                if col in initial_df_raw.columns:
                    new_row.loc[current_prediction_timestamp, col] = initial_df_raw.loc[
                        current_prediction_timestamp, col
                    ]
            if holiday_col in initial_df_raw.columns:
                new_row.loc[current_prediction_timestamp, holiday_col] = (
                    initial_df_raw.loc[current_prediction_timestamp, holiday_col]
                )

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
        features_all, new_df_timegpt = feature_engineering.engineer_features(
            history_plus_new.copy(),
            only_engineer_last_row=True,
            timegpt_df=timegpt_df,
            timegpt_start_date=timegpt_start_date,
        )

        if new_df_timegpt is not None:
            logger.info(
                f"New TimeGPT DataFrame generated for building {building_id} at timestamp {current_prediction_timestamp}."
            )
            timegpt_df = new_df_timegpt

        # Extract the last row (the one to predict)
        X_pred = features_all.iloc[[-1]].drop(Config.TARGET_COL, errors="ignore")
        X_pred = X_pred.drop("timegpt_prediction", errors="ignore")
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
        predicted_residual = model.predict(dpred)[0]

        # Reconstruct the final load prediction
        # timegpt_prediction_for_current_step should be in X_pred as it's a feature
        # if "timegpt_prediction" not in X_pred.columns:
        #     # This should ideally not happen if feature engineering is correct
        #     logger.error(
        #         "'timegpt_prediction' column missing from X_pred during walk-forward. Cannot reconstruct final prediction."
        #     )
        #     # Fallback or raise error, here we'll use 0 for timegpt part if missing, though this is problematic
        #     timegpt_prediction_for_current_step = 0.0
        # else:
        #     # Ensure we take a scalar if X_pred["timegpt_prediction"] is a Series/array
        #     timegpt_prediction_for_current_step = X_pred["timegpt_prediction"].iloc[0]

        if not isinstance(timegpt_df, pd.DataFrame):
            logger.error(
                "timegpt_df is not a DataFrame. Cannot retrieve TimeGPT prediction."
            )
            raise ValueError("Invalid timegpt_df provided for reconstruction.")

        timegpt_prediction_for_current_step = timegpt_df.loc[
            X_pred.index[0], "timegpt_prediction"
        ]

        final_load_prediction = predicted_residual + timegpt_prediction_for_current_step

        # Ensure final_load_prediction is not negative, if applicable (already done in construct_submission_df)
        # final_load_prediction = max(0, final_load_prediction) # Optional: if residuals can be very negative

        predictions_list.append(
            {
                "building_id": building_id,
                "prediction_time": current_prediction_timestamp,
                "predicted_load": float(
                    final_load_prediction
                ),  # Store the reconstructed load
            }
        )

        # Update history_df with the new RECONSTRUCTED load and exogenous features for next step
        # This is crucial as future lag/rolling features depend on the actual load, not the residual.
        history_df.loc[current_prediction_timestamp, Config.TARGET_COL] = (
            final_load_prediction
        )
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
    return predictions_list, timegpt_df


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
    ensure_dir(MODEL_DIR_RESIDUALS)  # Use the new directory for residuals
    logger.info(f"Using model directory for residuals: {MODEL_DIR_RESIDUALS}")
    logger.info(f"Script arguments: {args}")

    logger.info("Phase 1: Data Preparation & Feature Engineering")

    df_timegpt_a = data_preprocessing.load_timegpt_data(TIMEGPT_A_DATA)
    df_timegpt_b = data_preprocessing.load_timegpt_data(TIMEGPT_B_DATA)
    df_timegpt_c = data_preprocessing.load_timegpt_data(TIMEGPT_C_DATA)
    df_timegpt_d = data_preprocessing.load_timegpt_data(TIMEGPT_D_DATA)

    df_a_raw, df_a_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_A_DATA, df_timegpt_a
    )
    # cut the first month data from A away
    # df_a_raw = df_a_raw[df_a_raw.index >= "2024-02-01"]
    # df_a_with_data = df_a_with_data[df_a_with_data.index >= "2024-02-01"]

    df_b_raw, df_b_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_B_DATA, df_timegpt_b
    )
    df_c_raw, df_c_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_C_DATA, df_timegpt_c
    )
    df_d_raw, df_d_with_data = data_preprocessing.preprocess_data_building(
        BUILDING_D_DATA, df_timegpt_d
    )
    # df_x_raw, df_x_with_data = data_preprocessing.preprocess_data_building(
    #     BUILDING_X_DATA
    # )

    # Add building_id
    df_a_with_data["building_id"] = "A"
    df_b_with_data["building_id"] = "B"
    df_c_with_data["building_id"] = "C"
    df_d_with_data["building_id"] = "D"
    # df_x_with_data["building_id"] = "X"

    # Engineer features separately to ensure target-derived features are building-specific
    logger.info("Engineering features for Building A...")
    df_a_eng, _ = feature_engineering.engineer_features(df_a_with_data)

    logger.info("Engineering features for Building B...")
    df_b_eng, _ = feature_engineering.engineer_features(df_b_with_data)

    # Combine A and B after feature engineering
    df_ab_eng = pd.concat([df_a_eng, df_b_eng], ignore_index=False)
    df_ab_eng["building_id"] = df_ab_eng["building_id"].astype("category")

    logger.info("Engineering features for Building C...")
    df_c_eng, _ = feature_engineering.engineer_features(df_c_with_data)
    df_c_eng["building_id"] = df_c_eng["building_id"].astype("category")

    logger.info("Engineering features for Building D...")
    df_d_eng, _ = feature_engineering.engineer_features(df_d_with_data)
    df_d_eng["building_id"] = df_d_eng["building_id"].astype("category")

    # logger.info("Engineering features for Building X...")
    # df_x_eng = feature_engineering.engineer_features(df_x_with_data)
    # df_x_eng["building_id"] = df_x_eng["building_id"].astype("category")

    # combine ab and x
    # df_ab_x_eng = pd.concat([df_ab_eng, df_x_eng], ignore_index=False)

    # --- Handle Missing Target Values ---
    # Now that features are engineered, we drop rows where the target is NaN before training.
    # This prevents the model from training on data points with unknown outcomes.

    logger.info(f"Initial rows in combined A&B data: {len(df_ab_eng)}")
    df_ab_eng.dropna(subset=[Config.TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for A&B: {len(df_ab_eng)}")

    logger.info(f"Initial rows in ABX data: {len(df_ab_eng)}")
    df_ab_eng.dropna(subset=[Config.TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for ABX: {len(df_ab_eng)}")

    logger.info(f"Initial rows in C data: {len(df_c_eng)}")
    df_c_eng.dropna(subset=[Config.TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for C: {len(df_c_eng)}")

    logger.info(f"Initial rows in D data: {len(df_d_eng)}")
    df_d_eng.dropna(subset=[Config.TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for D: {len(df_d_eng)}")

    logger.info("Data preparation and cleaning complete. Ready for model training.")

    # Modify target to be the residual: actual_load - timegpt_prediction
    # Ensure 'timegpt_prediction' column exists and is aligned with TARGET_COL
    if "timegpt_prediction" not in df_ab_eng.columns:
        raise ValueError(
            "'timegpt_prediction' column not found in df_ab_eng. Cannot calculate residuals."
        )
    if "timegpt_prediction" not in df_c_eng.columns:
        raise ValueError(
            "'timegpt_prediction' column not found in df_c_eng. Cannot calculate residuals."
        )
    if "timegpt_prediction" not in df_d_eng.columns:
        raise ValueError(
            "'timegpt_prediction' column not found in df_d_eng. Cannot calculate residuals."
        )

    logger.info(
        "Calculating residuals for target variable (actual_load - timegpt_prediction)..."
    )
    y_ab = df_ab_eng[Config.TARGET_COL] - df_ab_eng["timegpt_prediction"]
    X_ab = df_ab_eng.drop(
        columns=[Config.TARGET_COL, "timegpt_prediction"]
    )  # TARGET_COL is original load, not residual

    y_c = df_c_eng[Config.TARGET_COL] - df_c_eng["timegpt_prediction"]
    X_c = df_c_eng.drop(columns=[Config.TARGET_COL])

    y_d = df_d_eng[Config.TARGET_COL] - df_d_eng["timegpt_prediction"]
    X_d = df_d_eng.drop(columns=[Config.TARGET_COL])

    # It's good practice to remove rows where the new target (residual) is NaN,
    # which could happen if timegpt_prediction had NaNs where TARGET_COL did not.
    # This also aligns X and y.
    X_ab = X_ab[~y_ab.isna()]
    y_ab.dropna(inplace=True)

    X_c = X_c[~y_c.isna()]
    y_c.dropna(inplace=True)

    X_d = X_d[~y_d.isna()]
    y_d.dropna(inplace=True)

    common_model_features = X_ab.columns.tolist()
    X_c = X_c.reindex(columns=common_model_features, fill_value=0)
    X_d = X_d.reindex(columns=common_model_features, fill_value=0)

    logger.info("Phase 2: Base Model Training (A+B)")
    # Train on all A+B data (no holdout/validation split)
    X_train_ab = X_ab.copy()
    y_train_ab = y_ab.copy()

    # logger.info(
    #     f"Base model training data (A+B): X_train_ab shape {X_train_ab.shape}, y_train_ab shape {y_train_ab.shape}"
    # )
    # tscv = TimeSeriesSplit(n_splits=args.tune_splits, test_size=args.tune_val_days * 24)

    building_id_dtype_for_pred = None
    if "building_id" in X_train_ab.columns:
        if X_train_ab["building_id"].dtype.name != "category":
            logger.warning(
                "'building_id' column in X_train_ab is not categorical. XGBoost's enable_categorical might not work as expected for this feature."
            )
        else:
            building_id_dtype_for_pred = X_train_ab["building_id"].dtype
    else:
        logger.warning("'building_id' column not found in X_train_ab.")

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

    # share the data plots with them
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

    param_grid = {
        "max_depth": [4, 5, 6],
        "eta": [0.01, 0.05, 0.1],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7, 0.8, 0.9],
        "alpha": [0.0, 0.1, 0.2],  # L1 regularization term
    }

    # param_grid = {
    #     "max_depth": [6],
    #     "eta": [0.05],
    #     "subsample": [0.7, 0.8, 0.9],
    #     "colsample_bytree": [0.7],
    #     "alpha": [
    #         0.0,
    #     ],  # L1 regularization term
    # }

    best_params, results_df, num_boost_round = modeling.tune_hyperparameters_xgboost(
        X_train_ab,
        y_train_ab,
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
    # exit()

    results_df.to_csv(TUNING_RESULTS_PATH, index=False)  # Use new path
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
    logger.info(f"Using base model params: {base_params}")

    logger.info("Training full base model on ALL A+B data (no holdout)...")
    # For final model, no early stopping, train on all data
    base_model = modeling.train_xgboost_model_fold(
        X_train_ab,
        y_train_ab,
        None,  # No validation set
        None,  # No validation set
        params=base_params,
        num_boost_round=num_boost_round,
        early_stopping_rounds=0,  # Pass 0 to disable early stopping
        verbose_eval=100,
    )
    base_model.save_model(BASE_MODEL_PATH)
    logger.info(f"Base model saved to {BASE_MODEL_PATH}")

    # Get feature importance (using 'gain')
    importance_gain = base_model.get_score(importance_type="gain")
    importance_df_gain = pd.DataFrame(
        {
            "feature": list(importance_gain.keys()),
            "gain": list(importance_gain.values()),
        }
    ).sort_values("gain", ascending=False)

    logger.info("\nFeature Importance (Gain):")
    logger.info(f"\n{importance_df_gain.to_string()}")

    logger.info("Phase 3: Fine-tuning models")
    # For C and D, use last 7 days as validation for early stopping
    val_days = 7
    # Building C
    c_val_cutoff = df_c_eng.index.max() - pd.Timedelta(days=val_days)
    X_train_c_ft = X_c[X_c.index < c_val_cutoff]
    y_train_c_ft = y_c[y_c.index < c_val_cutoff]
    X_val_c_ft = X_c[X_c.index >= c_val_cutoff]
    y_val_c_ft = y_c[y_c.index >= c_val_cutoff]

    logger.info(
        f"Building C fine-tuning data: Train shape {X_train_c_ft.shape}, Val shape {X_val_c_ft.shape}"
    )

    model_c_finetuned = xgb.Booster()
    if X_train_c_ft.empty or X_val_c_ft.empty:
        logger.warning("Building C fine-tuning data is empty. Using base model for C.")
        model_c_finetuned.load_model(BASE_MODEL_PATH)
    else:
        params_c_ft = base_params.copy()
        params_c_ft["eta"] = base_params.get("eta", 0.05) * args.ft_eta_multiplier
        logger.info(f"Fine-tuning params for C: {params_c_ft}")
        model_c_finetuned = modeling.train_xgboost_model_fold(
            X_train_c_ft,
            y_train_c_ft,
            X_val_c_ft,
            y_val_c_ft,
            params=params_c_ft,
            num_boost_round=args.num_boost_round_ft,
            early_stopping_rounds=args.early_stopping_rounds_ft,
            verbose_eval=50,
            pretrained_model=base_model,
        )
    model_c_finetuned.save_model(MODEL_C_FINETUNED_PATH)
    logger.info(f"Model C fine-tuned saved to {MODEL_C_FINETUNED_PATH}")

    # Building D
    d_val_cutoff = df_d_eng.index.max() - pd.Timedelta(days=val_days)
    X_train_d_ft = X_d[X_d.index < d_val_cutoff]
    y_train_d_ft = y_d[y_d.index < d_val_cutoff]
    X_val_d_ft = X_d[X_d.index >= d_val_cutoff]
    y_val_d_ft = y_d[y_d.index >= d_val_cutoff]

    logger.info(
        f"Building D fine-tuning data: Train shape {X_train_d_ft.shape}, Val shape {X_val_d_ft.shape}"
    )

    model_d_finetuned = xgb.Booster()
    if X_train_d_ft.empty or X_val_d_ft.empty:
        logger.warning("Building D fine-tuning data is empty. Using base model for D.")
        model_d_finetuned.load_model(BASE_MODEL_PATH)
    else:
        params_d_ft = base_params.copy()
        params_d_ft["eta"] = base_params.get("eta", 0.05) * args.ft_eta_multiplier
        logger.info(f"Fine-tuning params for D: {params_d_ft}")
        model_d_finetuned = modeling.train_xgboost_model_fold(
            X_train_d_ft,
            y_train_d_ft,
            X_val_d_ft,
            y_val_d_ft,
            params=params_d_ft,
            num_boost_round=args.num_boost_round_ft,
            early_stopping_rounds=args.early_stopping_rounds_ft,
            verbose_eval=50,
            pretrained_model=base_model,
        )
    model_d_finetuned.save_model(MODEL_D_FINETUNED_PATH)
    logger.info(f"Model D fine-tuned saved to {MODEL_D_FINETUNED_PATH}")

    logger.info("Phase 4: Generating predictions")
    all_building_predictions = []

    weather_cols_for_ffill = list(
        feature_engineering.DEFAULT_WEATHER_COL_CONFIG.values()
    )
    holiday_col_for_ffill = "is_public_holiday"

    final_base_model = xgb.Booster()
    final_base_model.load_model(BASE_MODEL_PATH)
    final_model_c = xgb.Booster()
    final_model_c.load_model(MODEL_C_FINETUNED_PATH)
    final_model_d = xgb.Booster()
    final_model_d.load_model(MODEL_D_FINETUNED_PATH)

    logger.info("Generating predictions for Building A...")
    preds_a, timegpt_df_a = predict_walk_forward(
        final_base_model,
        df_a_raw.copy(),
        30 * 24,
        "A",
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
        timegpt_df=df_timegpt_a,
    )
    all_building_predictions.extend(preds_a)
    if timegpt_df_a is not None:
        timegpt_df_a.to_csv(  # Save TimeGPT features for Building A
            os.path.join(MODEL_DIR_RESIDUALS, "timegpt_features_a.csv"),
            index=False,
        )
    else:
        logger.warning(
            "No TimeGPT features DataFrame generated for Building A. Not saving csv."
        )

    # logger.info("Generating predictions for Building B...")
    # # building b's data ends on 2024-12-21, so we need to predict 10 extra days
    # # to match the 30-day prediction window
    # preds_b = predict_walk_forward(
    #     final_base_model,
    #     df_b_raw.copy(),
    #     41 * 24,
    #     "B",
    #     common_model_features,
    #     weather_cols_for_ffill,
    #     holiday_col_for_ffill,
    #     building_id_dtype_for_pred,
    #     timegpt_df=df_timegpt_b,
    #     # timegpt_start_date="2024-06-28 00:00:00",  # Start date for TimeGPT features
    # )
    # all_building_predictions.extend(preds_b)

    # logger.info("Generating predictions for Building C...")
    # preds_c = predict_walk_forward(
    #     final_model_c,
    #     df_c_raw.copy(),
    #     30 * 24,
    #     "C",
    #     common_model_features,
    #     weather_cols_for_ffill,
    #     holiday_col_for_ffill,
    #     building_id_dtype_for_pred,
    #     timegpt_df=df_timegpt_c,
    # )
    # all_building_predictions.extend(preds_c)

    # logger.info("Generating predictions for Building D...")
    # preds_d = predict_walk_forward(
    #     final_model_d,
    #     df_d_raw.copy(),
    #     30 * 24,
    #     "D",
    #     common_model_features,
    #     weather_cols_for_ffill,
    #     holiday_col_for_ffill,
    #     building_id_dtype_for_pred,
    #     timegpt_df=df_timegpt_d,
    # )
    # all_building_predictions.extend(preds_d)

    predictions_df = pd.DataFrame(all_building_predictions)
    if not predictions_df.empty:
        predictions_df["prediction_time"] = pd.to_datetime(
            predictions_df["prediction_time"]
        )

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
