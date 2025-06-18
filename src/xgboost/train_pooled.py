"""
Orchestration script for XGBoost-based cooling load forecasting for the specified Building.
"""

import logging
import os
import xgboost as xgb
import lightgbm as lgb
import numpy as np

import pandas as pd
# from sklearn.model_selection import TimeSeriesSplit

from src.xgboost import data_preprocessing, feature_engineering, modeling

# Define constants for data paths
BUILDING_A_DATA = "data/cooling_load_calculated/Building_A_summary_table.csv"
BUILDING_B_DATA = "data/cooling_load_calculated/Building_B_summary_table.csv"
BUILDING_C_DATA = "data/cooling_load_calculated/Building_C_summary_table.csv"
BUILDING_D_DATA = "data/cooling_load_calculated/Building_D_summary_table.csv"

MODEL_DIR = "results/xgboost_pooled/"
BASE_MODEL_PATH = os.path.join(MODEL_DIR, "base_model.json")
MODEL_C_FINETUNED_PATH = os.path.join(MODEL_DIR, "model_c_finetuned.json")
MODEL_D_FINETUNED_PATH = os.path.join(MODEL_DIR, "model_d_finetuned.json")
SUBMISSION_FILE_PATH = "test.csv"  # Deliverable
ALL_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "all_buildings_predictions.csv")


TARGET_COL = "total_cooling_load"

logger = logging.getLogger(__name__)

# Global variables for model paths - will be updated in main()
MODEL_DIR = "results/xgboost_pooled/" # Default, will be changed by model_type
BASE_MODEL_PATH = ""
MODEL_C_FINETUNED_PATH = ""
MODEL_D_FINETUNED_PATH = ""
ALL_PREDICTIONS_PATH = ""
SUBMISSION_FILE_PATH = "test.csv"  # Deliverable, name is fixed


def ensure_dir(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)
    # Also ensure parent directory of files if they are specified with subdirs not covered by MODEL_DIR
    for path_var in [BASE_MODEL_PATH, MODEL_C_FINETUNED_PATH, MODEL_D_FINETUNED_PATH, ALL_PREDICTIONS_PATH]:
        if path_var: # ensure only if path is set
            parent_dir = os.path.dirname(path_var)
            if parent_dir and not os.path.exists(parent_dir):
                os.makedirs(parent_dir)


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
    building_id_target_dtype,
    model_type='xgboost', # Added model_type argument
):
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods using {model_type}."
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

        if model_type == 'xgboost':
            dpred = xgb.DMatrix(X_pred, enable_categorical=True)
            # XGBoost model's predict method might need iteration_range if early stopping was used
            # Assuming model object is a Booster and best_iteration is available if needed.
            # If model is from scikit-learn API, it might be model.predict(X_pred, iteration_range=(0, model.best_iteration))
            # For a raw Booster, it's model.predict(dpred, iteration_range=(0, model.best_iteration))
            # For simplicity, if early stopping was used, best_iteration is part of the saved model or handled by train function.
            # Here we assume `model.predict(dpred)` uses the best iteration by default after loading.
            prediction = model.predict(dpred)
        elif model_type == 'lightgbm':
            # LightGBM can use DataFrame directly.
            # Categorical features should be pd.CategoricalDtype in X_pred.
            # If early stopping was used, num_iteration=model.best_iteration should be used.
            if hasattr(model, 'best_iteration') and model.best_iteration is not None and model.best_iteration > 0 :
                prediction = model.predict(X_pred, num_iteration=model.best_iteration)
            else:
                prediction = model.predict(X_pred)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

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
    global MODEL_DIR, BASE_MODEL_PATH, MODEL_C_FINETUNED_PATH, MODEL_D_FINETUNED_PATH, ALL_PREDICTIONS_PATH

    model_type = args.model_type
    logger.info(f"Selected model type: {model_type}")

    if model_type == 'xgboost':
        MODEL_DIR = "results/xgboost_pooled/"
    elif model_type == 'lightgbm':
        MODEL_DIR = "results/lightgbm_pooled/"
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")

    BASE_MODEL_PATH = os.path.join(MODEL_DIR, "base_model.json" if model_type == 'xgboost' else "base_model.txt")
    MODEL_C_FINETUNED_PATH = os.path.join(MODEL_DIR, "model_c_finetuned.json" if model_type == 'xgboost' else "model_c_finetuned.txt")
    MODEL_D_FINETUNED_PATH = os.path.join(MODEL_DIR, "model_d_finetuned.json" if model_type == 'xgboost' else "model_d_finetuned.txt")
    ALL_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "all_buildings_predictions.csv")

    ensure_dir(MODEL_DIR) # Ensures MODEL_DIR and parent dirs of global paths are created
    logger.info(f"Using model directory: {MODEL_DIR} for {model_type}")
    logger.info(f"Script arguments: {args}")

    logger.info(f"Phase 1: Data Preparation & Feature Engineering (common for {model_type})")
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

    # Combine A and B after feature engineering
    df_ab_eng = pd.concat([df_a_eng, df_b_eng], ignore_index=False)
    df_ab_eng["building_id"] = df_ab_eng["building_id"].astype("category")

    logger.info("Engineering features for Building C...")
    df_c_eng = feature_engineering.engineer_features(df_c_with_data)
    df_c_eng["building_id"] = df_c_eng["building_id"].astype("category")

    logger.info("Engineering features for Building D...")
    df_d_eng = feature_engineering.engineer_features(df_d_with_data)
    df_d_eng["building_id"] = df_d_eng["building_id"].astype("category")

    # --- Handle Missing Target Values ---
    # Now that features are engineered, we drop rows where the target is NaN before training.
    # This prevents the model from training on data points with unknown outcomes.

    logger.info(f"Initial rows in combined A&B data: {len(df_ab_eng)}")
    df_ab_eng.dropna(subset=[TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for A&B: {len(df_ab_eng)}")

    logger.info(f"Initial rows in C data: {len(df_c_eng)}")
    df_c_eng.dropna(subset=[TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for C: {len(df_c_eng)}")

    logger.info(f"Initial rows in D data: {len(df_d_eng)}")
    df_d_eng.dropna(subset=[TARGET_COL], inplace=True)
    logger.info(f"Rows after dropping NaNs in target for D: {len(df_d_eng)}")

    logger.info("Data preparation and cleaning complete. Ready for model training.")

    y_ab = df_ab_eng[TARGET_COL]
    X_ab = df_ab_eng.drop(columns=[TARGET_COL])

    y_c = df_c_eng[TARGET_COL]
    X_c = df_c_eng.drop(columns=[TARGET_COL])

    y_d = df_d_eng[TARGET_COL]
    X_d = df_d_eng.drop(columns=[TARGET_COL])

    common_model_features = X_ab.columns.tolist()
    X_c = X_c.reindex(columns=common_model_features, fill_value=0)
    X_d = X_d.reindex(columns=common_model_features, fill_value=0)

    logger.info(f"Phase 2: Base Model Training (A+B) using {model_type}")
    # Train on all A+B data (no holdout/validation split)
    X_train_ab = X_ab.copy()
    y_train_ab = y_ab.copy()

    logger.info(
        f"Base model training data (A+B): X_train_ab shape {X_train_ab.shape}, y_train_ab shape {y_train_ab.shape}"
    )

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

    # param_grid = {
    #     "max_depth": [4, 5],
    #     "eta": [0.01, 0.05],
    #     "subsample": [0.7, 0.8],
    #     "colsample_bytree": [0.7, 0.8],
    # }

    best_params = None
    if model_type == 'xgboost':
        param_grid = { # XGBoost specific grid
            "max_depth": [6],
            "eta": [0.05], # learning_rate
            "subsample": [0.9],
            "colsample_bytree": [0.7, 0.8],
        }
        default_params_tune = default_params # Defined earlier for XGBoost
        logger.info(f"Starting XGBoost hyperparameter tuning for base model...")
        best_params, results_df = modeling.tune_hyperparameters_xgboost(
            X_train_ab,
            y_train_ab,
            param_grid=param_grid,
            cv_strategy="stratified", # As per original
            default_params=default_params_tune,
            num_boost_round=args.num_boost_round_train,
            early_stopping_rounds=50, # Standard early stopping for tuning
        )
    elif model_type == 'lightgbm':
        # Placeholder LightGBM parameters as per instructions
        lgb_default_params_tune = {
            "objective": "regression_l1",
            "metric": "rmse",
            "random_state": args.random_seed,
            "n_jobs": -1,
            "verbose": -1,
        }
        # Using args for num_boost_round_train and others if available, else placeholders
        lgb_param_grid = {
            "learning_rate": [0.05, 0.1],
            "n_estimators": [args.num_boost_round_train // 2, args.num_boost_round_train],
            "max_depth": [5, 7], # LightGBM often uses -1 (no limit) but can be tuned
            "num_leaves": [31, 61],
            "subsample": [args.subsample if hasattr(args, 'subsample') else 0.8], # Use arg if present
            "colsample_bytree": [args.colsample_bytree if hasattr(args, 'colsample_bytree') else 0.8], # Use arg if present
        }
        logger.info(f"Starting LightGBM hyperparameter tuning for base model...")
        best_params, results_df = modeling.tune_hyperparameters_lightgbm(
            X_train_ab,
            y_train_ab,
            param_grid=lgb_param_grid,
            cv_strategy="stratified",
            default_params=lgb_default_params_tune,
            num_boost_round=args.num_boost_round_train, # Max rounds for each trial
            early_stopping_rounds=50,
        )

    logger.info(f"{model_type} Hyperparameter tuning results:")
    if results_df is not None:
      logger.info(results_df)
      results_df.to_csv(os.path.join(MODEL_DIR, f"{model_type}_tuning_results.csv"), index=False)

    if best_params is not None:
        logger.info(f"Best {model_type} parameters found: {best_params}")
        # For LightGBM, n_estimators from tuning grid might be different from num_boost_round for final training
        # We'll use args.num_boost_round_train for final training rounds for consistency,
        # but apply other tuned params.
        final_train_params = best_params.copy()
        if model_type == 'lightgbm' and 'n_estimators' in final_train_params:
            del final_train_params['n_estimators'] # num_boost_round is passed separately to train_lightgbm_model_fold
    else:
        logger.warning(f"No best parameters found during {model_type} tuning. Using script defaults.")
        if model_type == 'xgboost':
            final_train_params = {
                "objective": "reg:squarederror", "eval_metric": "rmse",
                "eta": args.eta, "max_depth": args.max_depth,
                "subsample": args.subsample, "colsample_bytree": args.colsample_bytree,
                "tree_method": "hist", "seed": args.random_seed,
            }
        else: # LightGBM defaults
            final_train_params = {
                "objective": "regression_l1", "metric": "rmse",
                "learning_rate": 0.05, "num_leaves": 31, "max_depth": -1,
                "subsample": args.subsample if hasattr(args, 'subsample') else 0.8,
                "colsample_bytree": args.colsample_bytree if hasattr(args, 'colsample_bytree') else 0.8,
                "random_state": args.random_seed, "n_jobs": -1, "verbose": -1,
            }
    logger.info(f"Using base model params for {model_type}: {final_train_params}")

    logger.info(f"Training full base {model_type} model on ALL A+B data (no holdout)...")
    if model_type == 'xgboost':
        base_model = modeling.train_xgboost_model_fold(
            X_train_ab, y_train_ab, None, None,
            params=final_train_params,
            num_boost_round=args.num_boost_round_train,
            early_stopping_rounds=0, verbose_eval=100,
        )
        base_model.save_model(BASE_MODEL_PATH)
    elif model_type == 'lightgbm':
        base_model = modeling.train_lightgbm_model_fold(
            X_train_ab, y_train_ab, None, None,
            params=final_train_params,
            num_boost_round=args.num_boost_round_train, # n_estimators effectively
            early_stopping_rounds=0, verbose_eval=100,
        )
        base_model.save_model(BASE_MODEL_PATH) # LightGBM saves as .txt
    logger.info(f"Base {model_type} model saved to {BASE_MODEL_PATH}")

    # Get feature importance (using 'gain' for XGBoost, 'gain' or 'split' for LightGBM)
    if model_type == 'xgboost':
        importance_gain = base_model.get_score(importance_type="gain")
    elif model_type == 'lightgbm':
        # LightGBM's feature_importance() returns an array. Need to match with feature names.
        # Default importance type is 'split'. Use 'gain' for consistency if available.
        importance_values = base_model.feature_importance(importance_type='gain')
        feature_names = base_model.feature_name()
        importance_gain = dict(zip(feature_names, importance_values))

    importance_df_gain = pd.DataFrame(
        {
            "feature": list(importance_gain.keys()),
            "gain": list(importance_gain.values()),
        }
    ).sort_values("gain", ascending=False)

    logger.info(f"\n{model_type} Feature Importance (Gain):")
    logger.info(f"\n{importance_df_gain.to_string()}")
    importance_df_gain.to_csv(os.path.join(MODEL_DIR, f"{model_type}_feature_importance.csv"), index=False)


    logger.info(f"Phase 3: Fine-tuning {model_type} models")
    # For C and D, use last 7 days as validation for early stopping
    val_days = 7
    # Building C
    c_val_cutoff = df_c_eng.index.max() - pd.Timedelta(days=val_days)
    X_train_c_ft = X_c[X_c.index < c_val_cutoff]
    y_train_c_ft = y_c[y_c.index < c_val_cutoff]
    X_val_c_ft = X_c[X_c.index >= c_val_cutoff]
    y_val_c_ft = y_c[y_c.index >= c_val_cutoff]

    logger.info(
        f"Building C {model_type} fine-tuning data: Train shape {X_train_c_ft.shape}, Val shape {X_val_c_ft.shape}"
    )

    # Load the trained base model to pass as pretrained_model / init_model
    if model_type == 'xgboost':
        loaded_base_model_for_ft = xgb.Booster()
        loaded_base_model_for_ft.load_model(BASE_MODEL_PATH)
    elif model_type == 'lightgbm':
        loaded_base_model_for_ft = lgb.Booster(model_file=BASE_MODEL_PATH)

    if X_train_c_ft.empty or X_val_c_ft.empty:
        logger.warning(f"Building C fine-tuning data is empty. Using base {model_type} model for C.")
        # Simply copy base model file if no fine-tuning data
        if model_type == 'xgboost':
            model_c_finetuned = xgb.Booster()
            model_c_finetuned.load_model(BASE_MODEL_PATH) # Or copy file
        elif model_type == 'lightgbm':
            model_c_finetuned = lgb.Booster(model_file=BASE_MODEL_PATH) # Or copy file
    else:
        params_c_ft = final_train_params.copy() # Start with best base params
        if model_type == 'xgboost':
            params_c_ft["eta"] = final_train_params.get("eta", 0.05) * args.ft_eta_multiplier
        elif model_type == 'lightgbm':
            params_c_ft["learning_rate"] = final_train_params.get("learning_rate", 0.05) * args.ft_eta_multiplier
            if 'n_estimators' in params_c_ft: del params_c_ft['n_estimators'] # Use num_boost_round_ft

        logger.info(f"Fine-tuning {model_type} params for C: {params_c_ft}")

        if model_type == 'xgboost':
            model_c_finetuned = modeling.train_xgboost_model_fold(
                X_train_c_ft, y_train_c_ft, X_val_c_ft, y_val_c_ft,
                params=params_c_ft,
                num_boost_round=args.num_boost_round_ft,
                early_stopping_rounds=args.early_stopping_rounds_ft,
                verbose_eval=50,
                pretrained_model=loaded_base_model_for_ft,
            )
        elif model_type == 'lightgbm':
            model_c_finetuned = modeling.train_lightgbm_model_fold(
                X_train_c_ft, y_train_c_ft, X_val_c_ft, y_val_c_ft,
                params=params_c_ft,
                num_boost_round=args.num_boost_round_ft,
                early_stopping_rounds=args.early_stopping_rounds_ft,
                verbose_eval=50,
                pretrained_model=loaded_base_model_for_ft, # init_model for LightGBM
            )
    model_c_finetuned.save_model(MODEL_C_FINETUNED_PATH)
    logger.info(f"Model C fine-tuned ({model_type}) saved to {MODEL_C_FINETUNED_PATH}")

    # Building D
    d_val_cutoff = df_d_eng.index.max() - pd.Timedelta(days=val_days)
    X_train_d_ft = X_d[X_d.index < d_val_cutoff]
    y_train_d_ft = y_d[y_d.index < d_val_cutoff]
    X_val_d_ft = X_d[X_d.index >= d_val_cutoff]
    y_val_d_ft = y_d[y_d.index >= d_val_cutoff]

    logger.info(
        f"Building D {model_type} fine-tuning data: Train shape {X_train_d_ft.shape}, Val shape {X_val_d_ft.shape}"
    )

    if X_train_d_ft.empty or X_val_d_ft.empty:
        logger.warning(f"Building D fine-tuning data is empty. Using base {model_type} model for D.")
        if model_type == 'xgboost':
            model_d_finetuned = xgb.Booster()
            model_d_finetuned.load_model(BASE_MODEL_PATH)
        elif model_type == 'lightgbm':
            model_d_finetuned = lgb.Booster(model_file=BASE_MODEL_PATH)
    else:
        params_d_ft = final_train_params.copy()
        if model_type == 'xgboost':
            params_d_ft["eta"] = final_train_params.get("eta", 0.05) * args.ft_eta_multiplier
        elif model_type == 'lightgbm':
            params_d_ft["learning_rate"] = final_train_params.get("learning_rate", 0.05) * args.ft_eta_multiplier
            if 'n_estimators' in params_d_ft: del params_d_ft['n_estimators']

        logger.info(f"Fine-tuning {model_type} params for D: {params_d_ft}")
        if model_type == 'xgboost':
            model_d_finetuned = modeling.train_xgboost_model_fold(
                X_train_d_ft, y_train_d_ft, X_val_d_ft, y_val_d_ft,
                params=params_d_ft,
                num_boost_round=args.num_boost_round_ft,
                early_stopping_rounds=args.early_stopping_rounds_ft,
                verbose_eval=50,
                pretrained_model=loaded_base_model_for_ft,
            )
        elif model_type == 'lightgbm':
            model_d_finetuned = modeling.train_lightgbm_model_fold(
                X_train_d_ft, y_train_d_ft, X_val_d_ft, y_val_d_ft,
                params=params_d_ft,
                num_boost_round=args.num_boost_round_ft,
                early_stopping_rounds=args.early_stopping_rounds_ft,
                verbose_eval=50,
                pretrained_model=loaded_base_model_for_ft,
            )
    model_d_finetuned.save_model(MODEL_D_FINETUNED_PATH)
    logger.info(f"Model D fine-tuned ({model_type}) saved to {MODEL_D_FINETUNED_PATH}")

    logger.info(f"Phase 4: Generating predictions using {model_type}")
    all_building_predictions = []

    weather_cols_for_ffill = list(
        feature_engineering.DEFAULT_WEATHER_COL_CONFIG.values()
    )
    holiday_col_for_ffill = "is_public_holiday"

    if model_type == 'xgboost':
        final_base_model = xgb.Booster()
        final_base_model.load_model(BASE_MODEL_PATH)
        final_model_c = xgb.Booster()
        final_model_c.load_model(MODEL_C_FINETUNED_PATH)
        final_model_d = xgb.Booster()
        final_model_d.load_model(MODEL_D_FINETUNED_PATH)
    elif model_type == 'lightgbm':
        final_base_model = lgb.Booster(model_file=BASE_MODEL_PATH)
        final_model_c = lgb.Booster(model_file=MODEL_C_FINETUNED_PATH)
        final_model_d = lgb.Booster(model_file=MODEL_D_FINETUNED_PATH)
    else: # Should not happen
        raise ValueError(f"Cannot load models for unsupported model_type: {model_type}")


    logger.info(f"Generating predictions for Building A using {model_type}...")
    preds_a = predict_walk_forward(
        final_base_model,
        df_a_raw.copy(),
        30 * 24,
        "A",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
        model_type=model_type,
    )
    all_building_predictions.extend(preds_a)

    logger.info(f"Generating predictions for Building B using {model_type}...")
    # building b's data ends on 2024-12-21, so we need to predict 10 extra days
    # to match the 30-day prediction window
    preds_b = predict_walk_forward(
        final_base_model,
        df_b_raw.copy(),
        41 * 24, # Predict extra days for B
        "B",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
        model_type=model_type,
    )
    all_building_predictions.extend(preds_b)

    logger.info(f"Generating predictions for Building C using {model_type}...")
    preds_c = predict_walk_forward(
        final_model_c,
        df_c_raw.copy(),
        30 * 24,
        "C",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
        model_type=model_type,
    )
    all_building_predictions.extend(preds_c)

    logger.info(f"Generating predictions for Building D using {model_type}...")
    preds_d = predict_walk_forward(
        final_model_d,
        df_d_raw.copy(),
        30 * 24,
        "D",
        feature_engineering.engineer_features,
        TARGET_COL,
        common_model_features,
        weather_cols_for_ffill,
        holiday_col_for_ffill,
        building_id_dtype_for_pred,
        model_type=model_type,
    )
    all_building_predictions.extend(preds_d)

    predictions_df = pd.DataFrame(all_building_predictions)
    if not predictions_df.empty:
        predictions_df["prediction_time"] = pd.to_datetime(
            predictions_df["prediction_time"]
        )
        # submission_df = predictions_df.copy()

        # # Sort by building_id and prediction_time to ensure proper ordering
        # submission_df = submission_df.sort_values(["building_id", "prediction_time"])

        # # for building A and B, remove any rows that are before 2025-01-01 00:00 or after 2025-01-30 23:00
        # # for building C and D, remove any rows that are before 2025-06-01 00:00 or after 2025-06-30 23:00
        # submission_df = submission_df[
        #     (
        #         (
        #             (submission_df["building_id"].isin(["A", "B"]))
        #             & (
        #                 (submission_df["prediction_time"] >= "2025-01-01 00:00")
        #                 & (submission_df["prediction_time"] <= "2025-01-30 23:00")
        #             )
        #         )
        #         | (
        #             (submission_df["building_id"].isin(["C", "D"]))
        #             & (
        #                 (submission_df["prediction_time"] >= "2024-06-01 00:00")
        #                 & (submission_df["prediction_time"] <= "2024-06-30 23:00")
        #             )
        #         )
        #     )
        # ]

        # # check that there are 720 rows for each building
        # for building in ["A", "B", "C", "D"]:
        #     building_rows = submission_df[
        #         submission_df["building_id"].str.startswith(building)
        #     ]
        #     if len(building_rows) != 720:
        #         logger.warning(
        #             f"Building {building} has {len(building_rows)} rows, expected 720."
        #         )
        #     else:
        #         logger.info(
        #             f"Building {building} has {len(building_rows)} rows as expected."
        #         )

        # # Transform building_id from 'A', 'B', 'C', 'D' to 'BuildingA_1', 'BuildingB_1', etc.
        # # with incrementing indices for each timestamp within each building
        # submission_df["row_number"] = (
        #     submission_df.groupby("building_id").cumcount() + 1
        # )
        # submission_df["building_id"] = submission_df.apply(
        #     lambda row: f"Building{row['building_id']}_{row['row_number']}", axis=1
        # )

        # # Drop the helper column
        # submission_df = submission_df.drop("row_number", axis=1)

        # submission_df.to_csv(
        #     SUBMISSION_FILE_PATH,
        #     index=False,
        #     columns=["building_id", "prediction_time", "predicted_load"],
        # )
        # logger.info(f"Submission predictions for C & D saved to {SUBMISSION_FILE_PATH}")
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
