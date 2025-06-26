import argparse
import os
import pandas as pd
import numpy as np
import logging
import xgboost as xgb
from sklearn.model_selection import train_test_split, TimeSeriesSplit

# Attempt to import from local src structure
try:
    from src.config import Config
    from src.xgboost import data_preprocessing_bdgp2, feature_engineering, modeling
    from src.xgboost.evaluation import nrmse
except ImportError:
    # Fallback for cases where the script might be run with a different PYTHONPATH
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.config import Config
    from src.xgboost import data_preprocessing_bdgp2, feature_engineering, modeling


# # Configure logging
# LOG_DIR = "logs"
# os.makedirs(LOG_DIR, exist_ok=True)
# log_filepath = os.path.join(
#     LOG_DIR, f"train_on_bdgp2_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
# )

# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S",
#     handlers=[
#         logging.FileHandler(log_filepath),
#         logging.StreamHandler(),
#     ],
# )
logger = logging.getLogger(__name__)

MODEL_OUTPUT_DIR = "results/xgboost/"
MODEL_NAME = "bdgp2_xgb_model.json"
PREPROCESSED_DATA_SAVE_PATH = os.path.join(
    MODEL_OUTPUT_DIR, "preprocessed_bdgp2_data_for_training.csv"
)
FEATURE_ENGINEERED_DATA_SAVE_PATH = os.path.join(
    MODEL_OUTPUT_DIR, "feature_engineered_bdgp2_data_for_training.csv"
)


# def get_weather_col_config_from_config():
#     """
#     Creates the weather_col_config dictionary for feature_engineering
#     based on Config.WEATHER_COLUMNS_TO_USE.
#     """
#     weather_config = {}
#     # Mapping from generic terms used in feature_engineering.py to potential actual names
#     # This needs to be maintained if feature_engineering.py changes its generic terms.
#     generic_to_actual_map = {
#         "temperature": [
#             "airTemperature",
#             "temperature",
#         ],  # List of possible names for 'temperature'
#         "wind_speed": ["windSpeed", "wind_speed"],
#         "humidity": ["relativeHumidity", "humidity"],
#         "global_solar_rad": ["globalSolarRadiation", "global_solar_rad"],
#         "direct_solar_rad": ["directSolarRadiation", "direct_solar_rad"],
#         "diffuse_solar_rad": ["diffuseSolarRadiation", "diffuse_solar_rad"],
#         "rainfall_daily": ["rainfall", "rainfall_daily"],
#         "dewpoint_temp_daily": [
#             "dewPointTemperature",
#             "dewpoint_temp_daily",
#             "dewTemperature",
#         ],
#     }

#     for generic_term, actual_names_list in generic_to_actual_map.items():
#         for actual_name_candidate in actual_names_list:
#             if actual_name_candidate in Config.WEATHER_COLUMNS_TO_USE:
#                 weather_config[generic_term] = actual_name_candidate
#                 break  # Found the mapping for this generic term

#     logger.info(
#         f"Generated weather_col_config for feature engineering: {weather_config}"
#     )
#     return weather_config


def main(run_hyperparameter_tuning=True):
    logger.info("--- Starting XGBoost Training on BDGP2 Data ---")

    # 1. Data Loading & Preprocessing (BDGP2 specific)
    logger.info("[1/7] Loading and preprocessing BDGP2 data...")
    try:
        # The preprocess_bdgp2_data function returns a DataFrame with DatetimeIndex
        # and 'unique_id' column.
        raw_bdgp2_df = data_preprocessing_bdgp2.preprocess_bdgp2_data()
        if raw_bdgp2_df.empty:
            logger.error(
                "Preprocessing of BDGP2 data resulted in an empty DataFrame. Exiting."
            )
            return
        os.makedirs(os.path.dirname(PREPROCESSED_DATA_SAVE_PATH), exist_ok=True)
        raw_bdgp2_df.to_csv(PREPROCESSED_DATA_SAVE_PATH)
        logger.info(f"Preprocessed BDGP2 data saved to {PREPROCESSED_DATA_SAVE_PATH}")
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

    # For a global model, we might concatenate or process all unique_id series.
    # The current `preprocess_bdgp2_data` should return a single DataFrame
    # with all series concatenated, indexed by 'ds' and with a 'unique_id' column.
    # If 'unique_id' is not used as a feature, it can be dropped or ignored.
    # For now, engineer_features will work on the whole DataFrame.
    # If 'unique_id' is categorical, XGBoost can handle it if enable_categorical=True.

    # Make 'unique_id' a category if it's not already, for potential use in XGBoost
    if "unique_id" in raw_bdgp2_df.columns:
        raw_bdgp2_df["unique_id"] = raw_bdgp2_df["unique_id"].astype("category")

    # 2. Feature Engineering
    logger.info("[2/7] Engineering features for BDGP2 data...")
    # weather_col_config = get_weather_col_config_from_config()

    # Ensure 'is_public_holiday' is not expected if not present
    # data_preprocessing_bdgp2.py does not add 'is_public_holiday'
    # so feature_engineering.py will skip holiday features, which is correct.
    df_feat = feature_engineering.engineer_features(raw_bdgp2_df)
    os.makedirs(os.path.dirname(FEATURE_ENGINEERED_DATA_SAVE_PATH), exist_ok=True)
    df_feat.to_csv(FEATURE_ENGINEERED_DATA_SAVE_PATH)
    logger.info(
        f"Feature engineered BDGP2 data saved to {FEATURE_ENGINEERED_DATA_SAVE_PATH}"
    )
    logger.info(f"Feature engineered data shape: {df_feat.shape}")

    # Drop rows with NaNs (from lags/rolling features)
    df_feat_cleaned = df_feat.dropna(
        subset=["total_cooling_load"]
    )  # Ensure target is not NaN
    # Further drop rows where any feature used by XGBoost might be NaN.
    # XGBoost can handle NaNs by default, but lags/rolling can create many at the start.
    # It's often better to remove rows where early lags make features NaN.
    # A more sophisticated approach might be needed depending on NaN patterns.
    df_feat_cleaned = df_feat_cleaned.dropna()  # General dropna for other feature NaNs
    logger.info(
        f"Data shape after dropping NaNs from features: {df_feat_cleaned.shape}"
    )

    if df_feat_cleaned.empty:
        logger.error(
            "DataFrame is empty after feature engineering and NaN removal. Cannot proceed."
        )
        return

    # 3. Train/Validation Split
    # For time series, validation should be a block of time after training.
    # Example: Use last 20% of data for validation if sorted by time.
    # Ensure data is sorted by time if not already done by preprocessing.
    # df_feat_cleaned = df_feat_cleaned.sort_index() # ds is the index

    target_col = "total_cooling_load"
    # Exclude 'unique_id' from X_cols if it's not intended as a feature,
    # or ensure it's handled as categorical by XGBoost.
    # For now, assume all other columns are features.
    X_cols = [col for col in df_feat_cleaned.columns if col != target_col]

    # Splitting: Hold out the last, e.g., 1 month for validation
    # This requires knowing the data's time range. A split by fraction is simpler here.
    # Or, use TimeSeriesSplit for CV and then train on a larger portion.
    # For simplicity, let's do a basic train/test split first.
    # Note: For proper time series validation, TimeSeriesSplit in tuning is better.
    # The split here is for a final validation before saving the model.

    # Ensure data is sorted if multiple unique_ids were concatenated without prior overall sort
    df_feat_cleaned = df_feat_cleaned.sort_index()

    # Example: Reserve last 30 days for validation (if data spans enough time)
    # This is a simplistic split for demonstration.
    # A more robust approach would use unique_id groups for splitting if series are short,
    # or a fixed date.
    split_date = df_feat_cleaned.index.max() - pd.Timedelta(days=30)
    train_df = df_feat_cleaned[df_feat_cleaned.index <= split_date]
    val_df = df_feat_cleaned[df_feat_cleaned.index > split_date]

    if train_df.empty or val_df.empty:
        logger.warning(
            "Train or validation split resulted in empty DataFrame. Using 80/20 random split for now. Review data range and splitting strategy."
        )
        # Fallback to random split if time split fails (not ideal for time series)
        train_df, val_df = train_test_split(
            df_feat_cleaned, test_size=0.2, shuffle=False
        )  # shuffle=False for some time-series semblance

    X_train, y_train = train_df[X_cols], train_df[target_col]
    X_val, y_val = val_df[X_cols], val_df[target_col]

    logger.info(f"Training set shape: X_train {X_train.shape}, y_train {y_train.shape}")
    logger.info(f"Validation set shape: X_val {X_val.shape}, y_val {y_val.shape}")

    # 4. Hyperparameter Tuning (Optional but Recommended)
    best_params = {  # Default parameters, can be overridden by tuning
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "eta": 0.05,
        "max_depth": 5,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": 42,
        "tree_method": "hist",  # Use hist for faster training with large datasets
    }

    if run_hyperparameter_tuning:
        logger.info("[4/7] Running cross-validation and hyperparameter tuning...")
        param_grid = {
            "max_depth": [5, 7],
            "eta": [0.03, 0.05, 0.1],
            "subsample": [0.7, 0.8],
            "colsample_bytree": [0.7, 0.8],
            # Add other parameters like 'lambda', 'alpha' if desired
        }
        # TimeSeriesSplit for cross-validation
        # Ensure X_train is sorted by time for TimeSeriesSplit if it contains multiple series
        # If X_train contains disjoint series from different unique_ids, TimeSeriesSplit might not be directly applicable
        # without grouping or careful handling. Assuming data is globally time-ordered for now.
        X_train_sorted = X_train.sort_index()
        y_train_sorted = y_train.loc[X_train_sorted.index]

        # tscv = TimeSeriesSplit(
        #     n_splits=3, test_size=24 * 30
        # )  # e.g., 3 splits, 30 days test size

        tuned_params, _, num_boost_round = modeling.tune_hyperparameters_xgboost(
            X_train_sorted,
            y_train_sorted,
            param_grid,
            cv_strategy="adaptive",
            default_params=best_params.copy(),
        )
        if tuned_params:
            best_params.update(tuned_params)
        logger.info(f"Best hyperparameters after tuning: {best_params}")
    else:
        logger.info("[4/7] Skipping hyperparameter tuning. Using default parameters.")

    # 5. Train Final Model
    logger.info(
        "[5/7] Training final model on combined train+validation data (or full training data)..."
    )
    # It's common to retrain on all available data (train_df + val_df) after tuning,
    # or just on train_df if val_df is strictly for final hold-out evaluation.
    # For simplicity, we'll train on X_train, y_train and use X_val, y_val for early stopping.

    dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
    dval = xgb.DMatrix(X_val, label=y_val, enable_categorical=True)

    evals = [(dtrain, "train"), (dval, "valid")]

    final_model = xgb.train(
        best_params,
        dtrain,
        num_boost_round=num_boost_round,  # Max rounds
        evals=evals,
        early_stopping_rounds=50,  # Stop if no improvement on validation metric for 50 rounds
        verbose_eval=100,  # Print evaluation results every 100 rounds
    )

    # 6. Save Model
    logger.info("[6/7] Saving the trained model...")
    os.makedirs(MODEL_OUTPUT_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_OUTPUT_DIR, MODEL_NAME)
    final_model.save_model(model_path)
    logger.info(f"Trained XGBoost model for BDGP2 data saved to: {model_path}")

    # 7. Evaluate on Validation Set (Example)
    logger.info("[7/7] Evaluating model on the validation set...")
    y_pred_val = final_model.predict(dval)

    # Ensure non-negative predictions
    y_pred_val[y_pred_val < 0] = 0

    nrmse_val = nrmse(y_val, y_pred_val)
    logger.info(f"Validation NRMSE: {nrmse_val:.4f}")

    # try:
    #     val_metrics = modeling.calculate_metrics(y_val, y_pred_val)
    #     logger.info(f"Validation Set Metrics: MAE={val_metrics['mae']:.4f}, RMSE={val_metrics['rmse']:.4f}, NRMSE={val_metrics['nrmse']:.4f}")
    # except Exception as e:
    #     logger.error(f"Could not calculate validation metrics: {e}")

    logger.info("--- XGBoost Training on BDGP2 Data Finished ---")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train XGBoost model on BDGP2 dataset."
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip hyperparameter tuning and use default parameters.",
    )
    args = parser.parse_args()

    main(run_hyperparameter_tuning=not args.no_tune)
