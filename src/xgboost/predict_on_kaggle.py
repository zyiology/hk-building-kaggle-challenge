import argparse
import os
import pandas as pd
import numpy as np
import logging
import xgboost as xgb

try:
    from src.config import Config
    from src.xgboost import data_preprocessing, feature_engineering, modeling
except ImportError:
    import sys

    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
    from src.config import Config
    from src.xgboost import data_preprocessing, feature_engineering


# # Configure logging
# LOG_DIR = "logs"
# os.makedirs(LOG_DIR, exist_ok=True)
# log_filepath = os.path.join(
#     LOG_DIR, f"predict_on_kaggle_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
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

# Configuration for Kaggle Prediction
# These should ideally be arguments or part of a more complex config system
KAGGLE_BUILDING_COOLING_LOAD_PATH_TEMPLATE = (
    "data/cooling_load_calculated/Building_{building_id}_summary_table.csv"
)
DEFAULT_KAGGLE_BUILDING_ID = "Building_A"  # Example
DEFAULT_MODEL_PATH = "results/xgboost/bdgp2_xgb_model.json"
PREDICTION_OUTPUT_DIR = "results/xgboost/kaggle_predictions/"
PREDICTION_FILENAME_TEMPLATE = "predictions_{building_id}_{timestamp}.csv"

# Prediction period for Kaggle (example for Jan 2025)
# This needs to match the competition requirements.
DEFAULT_PREDICTION_START_DATE = "2025-01-01 00:00:00"
DEFAULT_PREDICTION_END_DATE = "2025-01-30 23:00:00"


def generate_submission_predictions(
    model_path: str,
    building_id: str,
    prediction_start_date_str: str,
    prediction_end_date_str: str,
    output_dir: str,
    target_col: str = "total_cooling_load",
    return_predictions: bool = False,
):
    logger.info(f"--- Starting Kaggle Prediction for Building: {building_id} ---")
    logger.info(f"Using model from: {model_path}")
    logger.info(
        f"Prediction period: {prediction_start_date_str} to {prediction_end_date_str}"
    )

    # 1. Load Trained Model
    logger.info("[1/5] Loading trained XGBoost model...")
    if not os.path.exists(model_path):
        logger.error(f"Model file not found at {model_path}. Exiting.")
        return
    model = xgb.Booster()
    model.load_model(model_path)
    logger.info("Model loaded successfully.")

    # 2. Load and Preprocess Kaggle Data
    logger.info("[2/5] Loading and preprocessing Kaggle data...")
    kaggle_building_data_path = KAGGLE_BUILDING_COOLING_LOAD_PATH_TEMPLATE.format(
        building_id=building_id
    )
    if not os.path.exists(kaggle_building_data_path):
        logger.error(
            f"Kaggle data file for {building_id} not found at {kaggle_building_data_path}. Exiting."
        )
        # Attempt to create a dummy file path for data_preprocessing to run without erroring on file not found
        # This is mainly for dry runs where data isn't present.
        # data_preprocessing.py itself has print statements for FileNotFoundError.
        # This won't work if the script strictly needs the file.
        # For now, we assume the user ensures data is present for actual runs.
        # return # Exit if data truly missing

    try:
        # preprocess_data_building returns two dataframes, we need the one with future weather
        # The first df includes weather up to Jan 2025 (if available), second df has target NaNs dropped.
        # For prediction, we need weather for the prediction period.
        # The target 'total_cooling_load' will be NaN for the prediction period.
        df_kaggle_full_range, _ = data_preprocessing.preprocess_data_building(
            kaggle_building_data_path
        )

        if df_kaggle_full_range.empty:
            logger.error(
                "Preprocessing of Kaggle data resulted in an empty DataFrame. Exiting."
            )
            return

        # forward fill "total_cooling_load" to ensure we have a continuous series
        # This is a common practice to ensure the model has a complete time series for prediction.
        # df_kaggle_full_range[target_col] = df_kaggle_full_range[target_col].ffill()

        # add building_id as a column
        df_kaggle_full_range["building_id"] = building_id
        df_kaggle_full_range["building_id"] = df_kaggle_full_range[
            "building_id"
        ].astype("category")

        logger.info(
            f"Kaggle data preprocessed. Full range shape: {df_kaggle_full_range.shape}"
        )
    except FileNotFoundError:
        logger.error(
            f"Cooling load data file for {building_id} not found at {kaggle_building_data_path}"
        )
        return
    except Exception as e:
        logger.error(f"Error during Kaggle data preprocessing: {e}", exc_info=True)
        return

    # 3. Feature Engineering Preparation
    logger.info("[3/5] Preparing features for prediction...")
    # only keep the columns from Config.EXO_WEATHER_COLUMNS
    df_kaggle_full_range = df_kaggle_full_range[
        Config.EXO_OTHER_COLUMNS + Config.EXO_WEATHER_COLUMNS + [target_col]
    ]

    df_kaggle_engineered = feature_engineering.engineer_features(df_kaggle_full_range)

    # rearrange columns according to what model expects
    model_feature_names = model.feature_names
    if model_feature_names is None:
        logger.error(
            "Model does not have feature names. Cannot rearrange Kaggle data columns."
        )
        return
    df_kaggle_engineered = df_kaggle_engineered[
        list(model_feature_names) + [target_col]
    ]

    df_kaggle_names_set = set(df_kaggle_engineered.columns) - set([target_col])
    model_names_set = set(model_feature_names)
    # if the sets are not equal, return error
    if df_kaggle_names_set != model_names_set:
        raise ValueError(
            f"Mismatch between Kaggle data columns and model feature names.\n"
            f"Kaggle columns: {df_kaggle_names_set}\n"
            f"Model feature names: {model_names_set}"
        )

    df_X = df_kaggle_engineered.drop(columns=[target_col])
    df_y = df_kaggle_engineered[target_col]

    # model_finetuned = xgb.Booster()

    # Building C
    train_range = [
        pd.Timestamp("2024-02-01 00:00:00"),
        pd.Timestamp("2024-12-23 23:59:59"),
    ]
    X_train_ft = df_X[(df_X.index > train_range[0]) & (df_X.index < train_range[1])]
    y_train_ft = df_y[(df_y.index > train_range[0]) & (df_y.index < train_range[1])]

    # ffill NaNs in training set
    y_train_ft = y_train_ft.ffill()
    # X_val_ft = df_X[
    #     (df_X.index >= validation_range[0]) & (df_X.index <= validation_range[1])
    # ]
    # y_val_ft = df_y[
    #     (df_y.index >= validation_range[0]) & (df_y.index <= validation_range[1])
    # ]

    #     if X_train_ft.empty:
    #         raise ValueError(
    #             f"Not enough data for fine-tuning model. Training set shape: {X_train_ft.shape}"
    #         )
    #     else:
    #         best_params = {  # Default parameters, can be overridden by tuning
    #             "objective": "reg:squarederror",
    #             "eval_metric": "rmse",
    #             "eta": 0.05,
    #             "max_depth": 5,
    #             "subsample": 0.8,
    #             "colsample_bytree": 0.8,
    #             "seed": 42,
    #             "tree_method": "hist",  # Use hist for faster training with large datasets
    #         }
    #         # param_grid = {
    #         #     "max_depth": [5, 7],
    #         #     "eta": [0.03, 0.05, 0.1],
    #         #     "subsample": [0.7, 0.8],
    #         #     "colsample_bytree": [0.7, 0.8],
    #         #     # Add other parameters like 'lambda', 'alpha' if desired
    #         # }
    #         param_grid = {
    #             "max_depth": [5],
    #             "eta": [0.1],
    #             "subsample": [00.8],
    #             "colsample_bytree": [0.7, 0.8],
    #             # Add other parameters like 'lambda', 'alpha' if desired
    #         }
    #         tuned_params, _, num_boost_round = modeling.tune_hyperparameters_xgboost(
    #             X_train_ft,
    #             y_train_ft,
    #             param_grid,
    #             cv_strategy="adaptive",
    #             default_params=best_params.copy(),
    #         )
    #         best_params = tuned_params
    # #
    #     dtrain = xgb.DMatrix(X_train_ft, label=y_train_ft, enable_categorical=True)
    # model_finetuned = xgb.train(
    #     best_params,
    #     dtrain,
    #     num_boost_round=num_boost_round,  # Max rounds
    #     early_stopping_rounds=0,  # Stop if no improvement on validation metric for 50 rounds
    # )
    # model_filepath = f"results/xgboost/model_finetuned_{building_id}.json"
    # model_finetuned.save_model(model_filepath)
    # logger.info(f"Model fine-tuned saved to {model_filepath}")

    # 4. Walk-Forward Prediction
    logger.info("[4/5] Starting walk-forward prediction...")
    prediction_start_dt = pd.to_datetime(prediction_start_date_str)
    prediction_end_dt = pd.to_datetime(prediction_end_date_str)

    # get last timestamp which cooling load is available
    last_available_timestamp = df_kaggle_full_range.index[
        df_kaggle_full_range[target_col].notna()
    ].max()

    prediction_timestamps = pd.date_range(
        start=last_available_timestamp + pd.Timedelta(hours=1),
        end=prediction_end_dt,
        freq="h",
    )
    logger.info(
        f"Prediction timestamps generated from {last_available_timestamp + pd.Timedelta(hours=1)} to {prediction_end_dt}."
    )

    # History buffer: data before the prediction start time
    # We need enough data to generate lags for the first prediction point.
    # Max lag in feature_engineering is 168h. Add some buffer.
    buffer_hours = 168 + 72  # e.g., 10 days
    history_end_time = last_available_timestamp
    history_start_time = history_end_time - pd.Timedelta(
        hours=buffer_hours - 1
    )  # -1 because it's inclusive

    # df_kaggle_full_range should have DatetimeIndex
    # History contains actuals up to the point predictions begin
    history_df = df_kaggle_full_range[
        (df_kaggle_full_range.index >= history_start_time)
        & (df_kaggle_full_range.index <= history_end_time)
    ].copy()

    if history_df.empty:
        logger.error(
            f"Not enough historical data available before {prediction_start_dt} to perform walk-forward prediction. Exiting."
        )
        logger.error(
            f"History start: {history_start_time}, History end: {history_end_time}"
        )
        logger.error(
            f"Available data range in df_kaggle_full_range: {df_kaggle_full_range.index.min()} to {df_kaggle_full_range.index.max()}"
        )
        return

    all_predictions = []

    # Features used by the model (extract from the model if possible, or assume from training)
    # This is a potential weak point if feature set changes.
    # For now, assume engineer_features generates all necessary ones and we select non-target.

    temp_feature_df_for_cols = feature_engineering.engineer_features(history_df)
    model_feature_names = [
        col for col in temp_feature_df_for_cols.columns if col != target_col
    ]
    # A more robust way: save feature names during training and load them here.
    # For now, ensure `enable_categorical=True` if categoricals were used.
    # The loaded model should handle this if saved correctly.

    for i, current_timestamp in enumerate(prediction_timestamps):
        if i % 24 == 0:  # Log progress daily
            logger.info(
                f"Predicting for {current_timestamp} ({i + 1}/{len(prediction_timestamps)})"
            )

        # Row for the current prediction step (target is NaN)
        # Ensure all necessary weather/exog features are present for this timestamp
        if current_timestamp not in df_kaggle_full_range.index:
            logger.warning(
                f"Timestamp {current_timestamp} not found in preprocessed Kaggle data. Cannot generate features. Skipping prediction."
            )
            # This implies a gap in weather data for the prediction period.
            # We might need to append NaN or 0, or handle this based on competition rules.
            # For now, appending NaN to maintain output length.
            all_predictions.append(np.nan)
            continue

        current_step_data_row = df_kaggle_full_range.loc[[current_timestamp]].copy()
        current_step_data_row[target_col] = np.nan  # Target is unknown

        # Combine history with the current step's exog data
        combined_for_fe = pd.concat([history_df, current_step_data_row])

        # Re-run feature engineering on the combined (rolling) window
        # This ensures lags and rolling features are correctly calculated based on available history + current exog
        df_feat_eng_step = feature_engineering.engineer_features(combined_for_fe)

        model_feature_names = model.feature_names
        if model_feature_names is None:
            logger.error(
                "Model does not have feature names. Cannot extract features for prediction."
            )
            return
        # Get features for the current timestamp
        current_features_series = df_feat_eng_step.loc[[current_timestamp]][
            model_feature_names
        ]

        if current_features_series.isnull().values.any():
            logger.warning(
                f"NaN values found in features for {current_timestamp} before prediction. This might impact prediction quality."
            )
            # Potentially fill NaNs if XGBoost model wasn't trained to handle them, though default is ok.
            # current_features_series = current_features_series.fillna(method='ffill').fillna(method='bfill') # Example fill

        # Make prediction
        dtest_step = xgb.DMatrix(
            current_features_series, enable_categorical=True
        )  # Ensure enable_categorical if model used it
        prediction = model.predict(dtest_step)[0]
        prediction = max(0, prediction)  # Ensure non-negative
        all_predictions.append(prediction)

        # Update history: add the current step's data with the new prediction
        current_step_data_row[target_col] = prediction
        history_df = pd.concat([history_df, current_step_data_row])

        # Keep history buffer size manageable
        if len(history_df) > buffer_hours + 1:  # +1 for the current row just added
            history_df = history_df.tail(buffer_hours)

    # 5. Format and Save Predictions
    logger.info("[5/5] Formatting and saving predictions...")
    if len(all_predictions) != len(prediction_timestamps):
        logger.warning(
            f"Mismatch in number of predictions ({len(all_predictions)}) and timestamps ({len(prediction_timestamps)}). Padding with NaNs."
        )
        # Adjust all_predictions to match length of prediction_timestamps, padding with NaN
        # This case should ideally be handled more robustly if timestamps are skipped.
        # For now, this ensures the submission file has the right number of rows.
        # A better approach might be to store (timestamp, prediction) pairs and then reindex.

        # Create a Series with predictions, indexed by the timestamps they were made FOR
        # This is tricky if some timestamps were skipped. Let's assume for now they were not,
        # or that all_predictions contains NaNs for skipped ones.
        # If some timestamps were completely skipped, the lengths might not match.
        # A robust way:
        temp_pred_series = pd.Series(
            all_predictions, index=prediction_timestamps[: len(all_predictions)]
        )
        predictions_series = temp_pred_series.reindex(
            prediction_timestamps, fill_value=np.nan
        )

    else:
        predictions_series = pd.Series(all_predictions, index=prediction_timestamps)

    # Kaggle submission format is often: building_id, prediction_time, predicted_load
    # The 'building_id' in submission might need specific formatting e.g. BuildingA_1, BuildingA_2...
    # For now, using the provided building_id for all rows.
    submission_df = pd.DataFrame(
        {
            # "building_id": building_id,  # Or just the building name
            "prediction_time": predictions_series.index,
            "predicted_load": predictions_series.values,
        }
    )

    # only take times between start and end dates
    submission_df = submission_df[
        (submission_df["prediction_time"] >= prediction_start_dt)
        & (submission_df["prediction_time"] <= prediction_end_dt)
    ].copy()

    # Add building_id as the first column
    submission_df.insert(
        0,
        "building_id",
        [f"Building{building_id}_{i + 1}" for i in range(len(submission_df))],
    )

    # Ensure prediction_time is in 'YYYY-MM-DD HH:MM:SS' format if required
    submission_df["prediction_time"] = submission_df["prediction_time"].dt.strftime(
        "%Y-%m-%d %H:%M:%S"
    )

    os.makedirs(output_dir, exist_ok=True)
    timestamp_str = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")
    submission_filename = PREDICTION_FILENAME_TEMPLATE.format(
        building_id=building_id, timestamp=timestamp_str
    )
    submission_path = os.path.join(output_dir, submission_filename)
    submission_df.to_csv(submission_path, index=False)
    logger.info(f"Predictions saved to: {submission_path}")
    logger.info(f"--- Kaggle Prediction for {building_id} Finished ---")

    if return_predictions:
        return submission_df


def main():
    buildings = ["A", "B"]  # Example building IDs
    results: list[pd.DataFrame] = []
    for building_id in buildings:
        pred = generate_submission_predictions(
            model_path=DEFAULT_MODEL_PATH,
            building_id=f"{building_id}",
            prediction_start_date_str=DEFAULT_PREDICTION_START_DATE,
            prediction_end_date_str=DEFAULT_PREDICTION_END_DATE,
            output_dir=PREDICTION_OUTPUT_DIR,
            return_predictions=True,
        )
        if pred is not None:
            # Append the DataFrame to results list
            results.append(pred)

    # Combine all results into a single DataFrame if needed
    if results:
        combined_results = pd.concat(results, ignore_index=True)
        logger.info("Combined predictions for all buildings")
        output_csv = os.path.join(
            PREDICTION_OUTPUT_DIR,
            f"combined_predictions_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.csv",
        )
        combined_results.to_csv(output_csv, index=False)
        logger.info(f"Combined predictions saved to: {output_csv}")
    else:
        logger.warning("No predictions were generated.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate predictions for Kaggle using a trained XGBoost model."
    )
    parser.add_argument(
        "--building_id",
        type=str,
        default=DEFAULT_KAGGLE_BUILDING_ID,
        help="Building ID for Kaggle prediction (e.g., Building_A).",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Path to the trained XGBoost model file (.json).",
    )
    parser.add_argument(
        "--start_date",
        type=str,
        default=DEFAULT_PREDICTION_START_DATE,
        help="Start date for prediction (YYYY-MM-DD HH:MM:SS).",
    )
    parser.add_argument(
        "--end_date",
        type=str,
        default=DEFAULT_PREDICTION_END_DATE,
        help="End date for prediction (YYYY-MM-DD HH:MM:SS).",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=PREDICTION_OUTPUT_DIR,
        help="Directory to save the prediction CSV file.",
    )
    args = parser.parse_args()

    generate_submission_predictions(
        model_path=args.model_path,
        building_id=args.building_id,
        prediction_start_date_str=args.start_date,
        prediction_end_date_str=args.end_date,
        output_dir=args.output_dir,
    )
