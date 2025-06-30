import argparse
import os
import pandas as pd
import numpy as np
import logging
from neuralforecast import NeuralForecast # For loading the model
from src.config import Config
from src.kaggle_nhits.data_processing_kaggle_nhits import load_all_buildings_for_nhits

# --- Logging Setup ---
timestamp_str = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
log_filename = f"predict_nhits_kaggle_{timestamp_str}.log"
log_filepath = Config.PROJECT_ROOT / "logs" / "kaggle_nhits" / log_filename
log_filepath.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_filepath),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# --- Configuration ---
PREDICTION_OUTPUT_DIR = Config.PROJECT_ROOT / "results" / "nhits_kaggle" / "predictions"
PREDICTION_FILENAME_TEMPLATE = "submission_nhits_kaggle_{timestamp}.csv"


def generate_predictions_for_submission(
    model_path: str = str(Config.NHITS_KAGGLE_MODEL_SAVE_PATH),
    static_features_path: str = str(Config.NHITS_KAGGLE_STATIC_DF_CSV_PATH),
    output_dir: str = str(PREDICTION_OUTPUT_DIR),
) -> None:
    """
    Generates predictions for all Kaggle buildings and formats them for submission.

    Steps:
    1. Loads the trained NHiTS model.
    2. Loads static exogenous features (if used during training).
    3. Loads and preprocesses all Kaggle building data, including historical actuals (`y`)
       and future values for exogenous features.
    4. For each building specified in `Config.PREDICTION_DATES`:
        a. Prepares the historical data (`df` for `nf.predict()`) needed by the model.
        b. Prepares the future exogenous data (`futr_df` for `nf.predict()`) for the prediction window.
        c. Calls `nf_model.predict()` to get forecasts.
        d. Formats these forecasts into the Kaggle submission structure.
    5. Combines predictions from all buildings and saves to a single CSV file.

    Args:
        model_path (str): Path to the saved NeuralForecast model directory.
        static_features_path (str): Path to the CSV file containing static features.
        output_dir (str): Directory where the submission CSV will be saved.
    """
    logger.info(f"--- Starting NHiTS Kaggle Prediction Script ---")

    # 1. Load Trained Model
    logger.info(f"Loading trained NHiTS model from: {model_path}")
    if not os.path.exists(model_path): # NeuralForecast.load needs a directory
        logger.error(f"Model directory not found at {model_path}. Exiting.")
        return
    try:
        nf_model = NeuralForecast.load(path=model_path)
    except Exception as e:
        logger.error(f"Error loading NHiTS model: {e}", exc_info=True)
        return
    logger.info("NHiTS model loaded successfully.")

    # 2. Load Static Features
    static_df_all = None
    if os.path.exists(static_features_path):
        logger.info(f"Loading static features from: {static_features_path}")
        static_df_all = pd.read_csv(static_features_path)
        if "unique_id" in static_df_all.columns:
            static_df_all.set_index("unique_id", inplace=True)
        else:
            logger.warning("Static features CSV does not contain 'unique_id' column. Cannot set index.")
            static_df_all = None # Cannot use if unique_id is missing for indexing
    else:
        logger.warning(f"Static features file not found at {static_features_path}. Proceeding without static features if model allows.")
        # The model training script saves an empty static_df if no static features are used.
        # NeuralForecast should handle static_df=None if the model was trained without them.

    # 3. Load and Preprocess Kaggle Data
    logger.info("Loading and preprocessing all Kaggle building data...")
    # This df contains all data: unique_id, ds, y (actuals), and future exogenous features
    all_buildings_data_df = load_all_buildings_for_nhits()
    if all_buildings_data_df is None or all_buildings_data_df.empty:
        logger.error("Failed to load or preprocess Kaggle data. Exiting.")
        return

    # Ensure 'ds' is datetime
    all_buildings_data_df['ds'] = pd.to_datetime(all_buildings_data_df['ds'])

    all_formatted_predictions = []

    # 4. Iterate Through Buildings and Generate Predictions
    for building_key, date_range_str in Config.PREDICTION_DATES.items():
        logger.info(f"--- Generating predictions for Building: {building_key} ---")
        prediction_start_dt = pd.Timestamp(date_range_str[0])
        prediction_end_dt = pd.Timestamp(date_range_str[1])
        logger.info(f"Prediction period for {building_key}: {prediction_start_dt} to {prediction_end_dt}")

        # Filter data for the current building
        current_building_df = all_buildings_data_df[all_buildings_data_df["unique_id"] == building_key].copy()
        if current_building_df.empty:
            logger.warning(f"No data found for building {building_key} in the loaded dataset. Skipping.")
            continue

        # Prepare historical data (df for nf.predict)
        # This is data UP TO the prediction_start_dt (exclusive of start_dt)
        # NHiTS needs at least `input_size` of history.
        historical_df = current_building_df[current_building_df["ds"] < prediction_start_dt].copy()

        if len(historical_df) < Config.INPUT_SIZE:
            logger.warning(
                f"Building {building_key}: Historical data length ({len(historical_df)}) is less than model input_size ({Config.INPUT_SIZE}). "
                f"Predictions might be less accurate or fail if too short. Using all available history."
            )
        if historical_df.empty:
             logger.error(f"Building {building_key}: No historical data available before {prediction_start_dt}. Cannot predict. Skipping.")
             continue


        # Prepare future exogenous features (futr_df for nf.predict)
        # This is data FROM prediction_start_dt TO prediction_end_dt (inclusive)
        # It must contain unique_id, ds, and all columns in Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS
        futr_df = current_building_df[
            (current_building_df["ds"] >= prediction_start_dt) &
            (current_building_df["ds"] <= prediction_end_dt)
        ].copy()

        if futr_df.empty:
            logger.error(f"Building {building_key}: No future exogenous data available for the period {prediction_start_dt} to {prediction_end_dt}. Cannot predict. Skipping.")
            continue

        # Ensure all required future exogenous columns are present
        missing_futr_cols = [col for col in Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS if col not in futr_df.columns]
        if missing_futr_cols:
            logger.error(f"Building {building_key}: Missing future exogenous columns in futr_df: {missing_futr_cols}. Cannot predict. Skipping.")
            continue

        logger.info(f"Building {building_key}: Historical df for predict: {len(historical_df)} rows. Future exog df: {len(futr_df)} rows.")

        # Make predictions
        try:
            logger.info(f"Calling nf.predict for building {building_key}...")
            # Pass only the static features for the current building_key if static_df_all is available
            current_static_df = None
            if static_df_all is not None and building_key in static_df_all.index:
                 current_static_df = static_df_all.loc[[building_key]]

            predictions_df = nf_model.predict(df=historical_df, futr_df=futr_df, static_df=current_static_df)

            if predictions_df is None or predictions_df.empty:
                logger.warning(f"Building {building_key}: nf.predict returned empty or None. Skipping.")
                continue

            # Ensure 'ds' is datetime for filtering
            predictions_df['ds'] = pd.to_datetime(predictions_df['ds'])

            # Filter predictions to the exact required range (nf.predict might give more based on horizon)
            predictions_df = predictions_df[
                (predictions_df["ds"] >= prediction_start_dt) &
                (predictions_df["ds"] <= prediction_end_dt)
            ].copy()

            logger.info(f"Building {building_key}: Received {len(predictions_df)} predictions from model within the date range.")


        except Exception as e:
            logger.error(f"Error during prediction for building {building_key}: {e}", exc_info=True)
            continue

        # Format for submission
        # The model output column is typically the model name, e.g., 'NHITS'
        model_name = nf_model.models[0].__class__.__name__ # Get model name, e.g., "NHITS"
        if model_name not in predictions_df.columns:
            logger.error(f"Building {building_key}: Predicted column '{model_name}' not found in prediction output. Columns: {predictions_df.columns}. Skipping.")
            continue

        predictions_df["predicted_load"] = predictions_df[model_name].clip(lower=0) # Ensure non-negative

        # Create Kaggle 'building_id' format: BuildingA_1, BuildingA_2, ...
        # Sort by ds to ensure correct numbering
        predictions_df = predictions_df.sort_values(by="ds")
        predictions_df["building_id_kaggle"] = [
            f"Building{building_key}_{i+1}" for i in range(len(predictions_df))
        ]

        predictions_df["prediction_time"] = predictions_df["ds"].dt.strftime("%Y-%m-%d %H:%M:%S")

        formatted_preds = predictions_df[["building_id_kaggle", "prediction_time", "predicted_load"]].copy()
        formatted_preds.rename(columns={"building_id_kaggle": "building_id"}, inplace=True)

        all_formatted_predictions.append(formatted_preds)
        logger.info(f"Building {building_key}: Formatted {len(formatted_preds)} predictions.")

    # 5. Combine and Save Submission File
    if not all_formatted_predictions:
        logger.error("No predictions were generated for any building. Submission file will not be created.")
        return

    final_submission_df = pd.concat(all_formatted_predictions, ignore_index=True)
    logger.info(f"Total formatted predictions for submission: {len(final_submission_df)}")

    if final_submission_df.empty:
        logger.error("Final submission DataFrame is empty. No CSV will be saved.")
        return

    output_dir_path = Path(output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    submission_filename = PREDICTION_FILENAME_TEMPLATE.format(timestamp=timestamp_str)
    submission_filepath = output_dir_path / submission_filename

    final_submission_df.to_csv(submission_filepath, index=False)
    logger.info(f"Submission file saved to: {submission_filepath}")
    logger.info(f"--- NHiTS Kaggle Prediction Script Finished ---")


def main():
    parser = argparse.ArgumentParser(description="Generate NHiTS predictions for Kaggle submission.")
    # Add arguments if needed, e.g., to specify model path or output dir,
    # overriding Config defaults. For now, using values from Config.
    # parser.add_argument("--model_path", type=str, default=str(Config.NHITS_KAGGLE_MODEL_SAVE_PATH))
    # parser.add_argument("--static_path", type=str, default=str(Config.NHITS_KAGGLE_STATIC_DF_CSV_PATH))
    # parser.add_argument("--output_dir", type=str, default=str(PREDICTION_OUTPUT_DIR))
    args = parser.parse_args()

    generate_predictions_for_submission() # Using default paths from Config


if __name__ == "__main__":
    main()
