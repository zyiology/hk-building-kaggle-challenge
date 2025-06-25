import argparse
import logging
import os
import pandas as pd
import numpy as np

from neuralforecast.losses.pytorch import (
    MAE,
    MQLoss,
    MSE,
    RMSE,
)  # Add other common losses

# Ensure neuralforecast is installed in the environment
# For the subtask, we assume it is. For local dev, pip install neuralforecast
from neuralforecast import NeuralForecast
from neuralforecast.models import NBEATSx


# from neuralforecast.losses.pytorch import MAE # Default loss for NBEATSx is MAE
from neuralforecast.tsdataset import (
    TimeSeriesDataset,
)  # Not strictly needed for nf.fit(df=...)

from src.nbeatsx.data_preparation import prepare_nbeatsx_data
from src.modeling import nrmse

# Define constants for data paths and model storage
MODEL_DIR = "results/nbeatsx_pooled/"
POOLED_MODEL_FILENAME = "nbeatsx_pooled_model.pt"  # PyTorch model extension
ALL_PREDICTIONS_PATH = os.path.join(MODEL_DIR, "all_buildings_predictions_nbeatsx.csv")
SUBMISSION_FILE_PATH = "submission_nbeatsx.csv"  # Deliverable

TARGET_COL_INTERNAL = "y"  # NeuralForecast uses 'y'

logger = logging.getLogger(__name__)


def ensure_dir(directory: str):
    if not os.path.exists(directory):
        os.makedirs(directory)


def construct_submission_df(predictions_df: pd.DataFrame, output_path: str):
    """
    Constructs the submission DataFrame from NBEATSx predictions.
    NBEATSx output is typically wide format, with columns like 'NBEATSx', 'NBEATSx-lo-90', 'NBEATSx-hi-90'.
    We need the point forecast, typically in the column named after the model or 'NBEATSx-median' if using quantiles.
    """
    if predictions_df.empty:
        logger.warning("Predictions DataFrame is empty. Cannot create submission file.")
        # Create empty submission file as per format
        pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        ).to_csv(output_path, index=False)
        return

    # Assuming the point forecast is in a column named 'NBEATSx' or 'NBEATSx-median'
    # If quantiles are predicted, 'NBEATSx' might be median. Check NeuralForecast docs for exact col name.
    # For now, let's prioritize 'NBEATSx-median', then 'NBEATSx'
    forecast_col_options = ["NBEATSx-median", "NBEATSx"]
    forecast_col = None
    for col_option in forecast_col_options:
        if col_option in predictions_df.columns:
            forecast_col = col_option
            break

    if forecast_col is None:
        logger.error(
            f"Could not find expected forecast column in predictions. Available: {predictions_df.columns.tolist()}"
        )
        # Create empty submission file
        pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        ).to_csv(output_path, index=False)
        return

    # Create submission DataFrame
    sub_df = predictions_df[["unique_id", "ds", forecast_col]].copy()
    sub_df = sub_df.rename(
        columns={
            "unique_id": "building_id_orig",
            "ds": "prediction_time",
            forecast_col: "predicted_load",
        }
    )

    # Filter for the required prediction windows
    # Buildings A, B: 2025-01-01 to 2025-01-30 (30 days * 24 hours = 720 predictions)
    # Buildings C, D: 2024-06-01 to 2024-06-30 (30 days * 24 hours = 720 predictions)

    pred_windows = {
        "A": ("2025-01-01 00:00:00", "2025-01-30 23:00:00"),
        "B": (
            "2025-01-01 00:00:00",
            "2025-01-30 23:00:00",
        ),  # XGBoost had 41 days for B, check if NBEATSx needs same future window
        "C": ("2024-06-01 00:00:00", "2024-06-30 23:00:00"),
        "D": ("2024-06-01 00:00:00", "2024-06-30 23:00:00"),
    }

    filtered_dfs = []
    for b_id, (start_date, end_date) in pred_windows.items():
        temp_df = sub_df[sub_df["building_id_orig"] == b_id].copy()
        temp_df = temp_df[
            (temp_df["prediction_time"] >= pd.to_datetime(start_date))
            & (temp_df["prediction_time"] <= pd.to_datetime(end_date))
        ]
        # Ensure exactly 720 predictions per building, or log warning
        if len(temp_df) != 30 * 24:
            logger.warning(
                f"Building {b_id}: Expected {30 * 24} predictions, got {len(temp_df)} for the window {start_date} to {end_date}"
            )

        # Take first 720 if more, pad if less (though padding isn't ideal here)
        temp_df = temp_df.head(30 * 24)
        filtered_dfs.append(temp_df)

    if not filtered_dfs:
        logger.warning(
            "No predictions matched the required windows. Submission file will be empty or incomplete."
        )
        final_sub_df = pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        )
    else:
        final_sub_df = pd.concat(filtered_dfs)

    # Assign incremental row numbers per building for the final building_id format
    final_sub_df = final_sub_df.sort_values(["building_id_orig", "prediction_time"])
    final_sub_df["row_number"] = final_sub_df.groupby("building_id_orig").cumcount() + 1
    final_sub_df["building_id"] = final_sub_df.apply(
        lambda row: f"Building{row['building_id_orig']}_{row['row_number']}", axis=1
    )

    # Clip predicted_load to be non-negative
    final_sub_df["predicted_load"] = final_sub_df["predicted_load"].clip(lower=0)

    final_sub_df = final_sub_df[["building_id", "prediction_time", "predicted_load"]]
    final_sub_df.to_csv(output_path, index=False)
    logger.info(f"Submission file saved to {output_path}")


def main(args):
    ensure_dir(MODEL_DIR)
    logger.info(f"Using model directory: {MODEL_DIR}")
    logger.info(f"Script arguments: {args}")

    # --- Phase 1: Data Preparation ---
    logger.info("Phase 1: Preparing data for N-BEATSx")
    # Max date should cover the latest forecast horizon + any input_size needed by the model
    # For building A/B (Jan 2025 forecast), data up to end of Jan 2025 is needed for futr_exog
    # For building C/D (June 2024 forecast), data up to end of June 2024 is needed for futr_exog
    # Max date for data prep needs to be the latest of these.
    # The `prepare_nbeatsx_data` will generate features up to this max_date.
    # Forecast horizon `h` is 30 days (720 hours)
    max_data_prep_date = "2025-02-11 23:00:00"

    # Data for training base model (A+B) ends Dec 31, 2024.
    # Data for training C model ends May 31, 2024.
    # Data for training D model ends May 31, 2024.
    # Min date for data loading can be set to cover sufficient history for input_size.
    # Let's use a reasonable start, e.g., "2023-01-01" if data allows, or "2024-01-01"
    min_data_prep_date = (
        "2024-01-01 00:00:00"  # As per competition data start for training
    )

    df_all_long, static_df, futr_exog_list, hist_exog_list, stat_exog_list = (
        prepare_nbeatsx_data(
            building_ids=["A", "B", "C", "D"],
            min_date=min_data_prep_date,  # Affects how far back weather/holiday data is loaded/created
            max_date=max_data_prep_date,  # Affects how far into future weather/holiday data is created
        )
    )

    if df_all_long.empty:
        logger.error("Data preparation returned an empty DataFrame. Exiting.")
        return

    # Common NBEATSx parameters
    forecast_horizon = args.h  # 30 days * 24 hours/day

    # --- Phase 2: Pooled Model Training (Buildings A, B) ---
    logger.info("Phase 2: Pooled Model Training (Buildings A, B)")

    # Define training end dates for different sets of buildings
    train_end_dates = {
        "A": pd.to_datetime("2024-12-31 23:00:00"),
        "B": pd.to_datetime("2024-12-31 23:00:00"),
    }

    # Filter df_all_long to create train_df_pooled
    # Each series must end at its appropriate pre-forecast timestamp
    train_dfs_list = []
    for building_id, end_date in train_end_dates.items():
        temp_df = df_all_long[
            (df_all_long["unique_id"] == building_id) & (df_all_long["ds"] <= end_date)
        ].copy()
        train_dfs_list.append(temp_df)

    train_df_pooled = pd.concat(train_dfs_list)

    # static_df already contains all buildings A, B, C, D from prepare_nbeatsx_data
    # No need to filter static_df further for the pooled model.

    if train_df_pooled.empty:
        logger.error(
            "No training data for the pooled model. Skipping pooled model training."
        )
    else:
        logger.info(f"Training pooled model with {len(train_df_pooled)} rows for A, B.")
        # Ensure 'y' is numeric and handle NaNs (NBEATSx might handle internal imputation for y based on scaler)
        train_df_pooled["y"] = pd.to_numeric(train_df_pooled["y"], errors="coerce")

        # drop NaNs in 'y' if any, as NBEATSx requires numeric y without NaNs
        train_df_pooled = train_df_pooled.dropna(subset=["y"])

        # For exogenous vars, NaNs should be filled (e.g. with 0 or mean) before passing to fit/predict.
        # data_preparation.py should have handled filling for exogenous vars.

        pooled_model_nbeatsx = NBEATSx(
            h=forecast_horizon,
            input_size=args.input_size,  # Autoregressive lookback
            futr_exog_list=futr_exog_list,
            hist_exog_list=hist_exog_list,
            stat_exog_list=stat_exog_list,
            n_blocks=args.n_blocks,  # Example: [1,1,1] for identity, trend, seasonality
            mlp_units=args.mlp_units,  # Example: [[512,512],[512,512],[512,512]]
            stack_types=args.stack_types,  # Example: ['identity','trend','seasonality']
            loss=RMSE(),  # type: ignore # TODO: Make loss configurable via args
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            val_check_steps=args.val_check_steps,  # How often to check validation loss
            early_stop_patience_steps=args.early_stop_patience_steps,  # -1 to disable
            random_seed=args.random_seed,
        )

        nf_pooled = NeuralForecast(
            models=[pooled_model_nbeatsx],
            freq=args.freq,  # 'h' for hourly
        )

        # Fit the model
        # val_size: use last `forecast_horizon` steps of each series in train_df_pooled for validation
        # Or, if we want a larger validation set, e.g. 2 * forecast_horizon
        validation_size = args.val_size if args.val_size > 0 else forecast_horizon

        # static_df (covering all buildings) is passed to fit
        nf_pooled.fit(df=train_df_pooled, static_df=static_df, val_size=validation_size)

        # Save the model (saves the entire NeuralForecast object, or individual models)
        # For simplicity, saving the whole object. Can also extract and save model state_dict.
        nf_pooled.save(
            path=os.path.join(MODEL_DIR, POOLED_MODEL_FILENAME), overwrite=True
        )
        logger.info(
            f"Pooled N-BEATSx model saved to {os.path.join(MODEL_DIR, POOLED_MODEL_FILENAME)}"
        )

    # --- Phase 3: Generating predictions ---
    logger.info("Phase 3: Generating predictions")
    all_predictions_list = []

    # Determine forecast start dates for each building
    # Prediction length `h` is the same (720 hours)
    # Building A: Predict Jan 2025 (starts 2025-01-01 00:00)
    # Building B: Predict Jan 2025 (starts 2025-01-01 00:00)
    # Building C: Predict June 2024 (starts 2024-06-01 00:00)
    # Building D: Predict June 2024 (starts 2024-06-01 00:00)

    # The `df_all_long` contains all data including future exogenous features.
    # `nf.predict()` needs `futr_df` which is a dataframe with `unique_id`, `ds`, and `futr_exog_list` columns
    # for the exact forecast horizon `h`.

    # For pooled model, all buildings use the same model file.
    # Train end dates are handled by the data preparation for the pooled model.
    pooled_model_path = os.path.join(MODEL_DIR, POOLED_MODEL_FILENAME)

    if not os.path.exists(pooled_model_path):
        logger.error(
            f"Pooled model {POOLED_MODEL_FILENAME} not found. Cannot generate predictions."
        )
        # Create empty submission file
        pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        ).to_csv(SUBMISSION_FILE_PATH, index=False)
        return  # Or exit, depending on desired behavior

    logger.info(f"Loading pooled model from {pooled_model_path} for all predictions.")
    nf_predict = NeuralForecast.load(path=pooled_model_path)

    for building_id in ["A", "B", "C", "D"]:  # Iterate through all building IDs
        logger.info(
            f"Generating predictions for Building {building_id} using {POOLED_MODEL_FILENAME}"
        )

        # Create futr_df for this specific building and its forecast horizon
        # The 'ds' should start right after the training data ended for that model
        # and cover `h` periods.
        # However, nf.predict(df=...) can take the historical data and it will internally figure out
        # the part to use as input and what's future.
        # If we provide futr_df, it should contain unique_id, ds, and future exog vars for the horizon.

        # Let's prepare a dataframe that `predict` can use.
        # It needs historical data for context (input_size) and future exog vars for the horizon.
        # We can pass the relevant segment of df_all_long for the specific building.
        # The predict method will use the latest available data from this df to make forecasts.

        # Data needed for prediction: historical data up to prediction point + future exog for horizon `h`
        # For building A, history up to 2024-12-31 23:00, predict for Jan 2025.
        # So, df_for_predict should contain data for A up to 2025-01-30 23:00 (end of forecast period)

        # Determine the full range of data needed by predict for this building
        # History part: from (forecast_start - input_size) up to (forecast_start - 1 hour)
        # Future part: from forecast_start up to (forecast_start + h - 1 hour)
        # For simplicity, provide data up to the end of the forecast horizon.
        # NeuralForecast will handle splitting internally.

        df_predict_segment = df_all_long[df_all_long["unique_id"] == building_id].copy()

        if df_predict_segment.empty:
            logger.warning(
                f"No data found for building {building_id} in df_all_long. Skipping prediction."
            )
            continue

        # drop the missing y values in df_predict_segment
        df_predict_segment = df_predict_segment.dropna(subset=[TARGET_COL_INTERNAL])

        # Fill any NaNs in exogenous variables in the segment used for prediction (should be rare if data_prep is robust)
        for col in futr_exog_list + hist_exog_list:
            if (
                col in df_predict_segment.columns
                and df_predict_segment[col].isnull().any()
            ):
                logger.warning(
                    f"NaNs found in exogenous column {col} for building {building_id} before prediction. Filling with 0."
                )
                df_predict_segment[col] = df_predict_segment[col].fillna(0)

        static_df_predict = (
            static_df[static_df["unique_id"] == building_id].copy()
            if not static_df.empty
            else None
        )

        # extract the relevant future exogenous features for the prediction
        last_timestamp = df_predict_segment["ds"].max()
        forecast_start = last_timestamp + pd.Timedelta(hours=1)
        forecast_end = forecast_start + pd.Timedelta(hours=args.h - 1)
        futr_df_predict = df_all_long[
            (df_all_long["ds"] >= forecast_start)
            & (df_all_long["ds"] <= forecast_end)
            & (df_all_long["unique_id"] == building_id)
        ].copy()

        missing = nf_predict.get_missing_future(
            futr_df=futr_df_predict,
            df=df_predict_segment,
        )
        # if there's any missing, just add it to futr_df_predict with other columns all 0
        if not missing.empty:
            logger.warning(
                f"Missing future exogenous features for building {building_id} in forecast period. Filling with zeros."
            )
            # TODO
            # Fill missing future exogenous rows with zeros
            missing_futr = missing.copy()
            for col in futr_exog_list:
                missing_futr[col] = 0
            futr_df_predict = pd.concat(
                [futr_df_predict, missing_futr], ignore_index=True
            )

        try:
            # `predict` will forecast `h` steps starting from the end of the `df` provided,
            # or more precisely, it uses data up to the point of forecast for context.
            # It needs future values of futr_exog_list if they are used.
            # df_predict_segment already contains these future values.
            # Note: The `predict` method of NeuralForecast automatically uses the latest available data in `df_predict_segment`
            # for each `unique_id` to make forecasts. It aligns the static features as well.
            predictions_building = nf_predict.predict(
                df=df_predict_segment,  # This df_predict_segment is filtered for the current building_id
                static_df=static_df_predict,  # This static_df_predict is filtered for the current building_id
                futr_df=futr_df_predict,  # This contains future exogenous features for the forecast horizon
            )

            if predictions_building is not None and not predictions_building.empty:
                all_predictions_list.append(predictions_building)
            else:
                logger.warning(f"Predictions for building {building_id} are empty.")
        except Exception as e:
            logger.error(f"Error during prediction for building {building_id}: {e}")

    if not all_predictions_list:
        logger.error(
            "No predictions were generated for any building. Cannot create submission file."
        )
        # Create empty submission file
        pd.DataFrame(
            columns=["building_id", "prediction_time", "predicted_load"]
        ).to_csv(SUBMISSION_FILE_PATH, index=False)
        return

    all_predictions_df = pd.concat(all_predictions_list).reset_index()
    all_predictions_df.to_csv(ALL_PREDICTIONS_PATH, index=False)
    logger.info(f"All N-BEATSx predictions saved to {ALL_PREDICTIONS_PATH}")

    # Construct submission file
    construct_submission_df(all_predictions_df, SUBMISSION_FILE_PATH)

    logger.info("N-BEATSx script finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Train and predict with N-BEATSx model."
    )

    # Data related arguments
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="Frequency of the time series data (e.g., 'h', 'D').",
    )

    # NBEATSx model arguments
    parser.add_argument("--h", type=int, default=30 * 24, help="Forecast horizon.")
    parser.add_argument(
        "--input_size",
        type=int,
        default=2 * 30 * 24,
        help="Lookback window size (autoregressive input). Should be multiple of h for some NBEATSx variants, but generally flexible.",
    )
    # Example: --n_blocks "[1,1,1]" --mlp_units "[[256,256],[256,256],[256,256]]" --stack_types "['identity','trend','seasonality']"
    parser.add_argument(
        "--n_blocks",
        type=str,
        default="[1,1,1]",
        help="List of integers for number of blocks per stack. Pass as a string e.g., '[1,1,1]'.",
    )
    parser.add_argument(
        "--mlp_units",
        type=str,
        default="[[256,256],[256,256],[256,256]]",
        help="List of lists for MLP units per stack. Pass as a string e.g., '[[256,256],[256,256]]'.",
    )
    parser.add_argument(
        "--stack_types",
        type=str,
        default="['identity','trend','seasonality']",
        help="List of stack types. Pass as a string e.g., 'identity','trend','seasonality'",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="MAE",
        help="Loss function from NeuralForecast.losses.pytorch (e.g., MAE, MQLoss).",
    )

    # Training arguments
    parser.add_argument(
        "--max_steps", type=int, default=1000, help="Maximum training steps."
    )
    parser.add_argument(
        "--learning_rate", type=float, default=1e-3, help="Learning rate."
    )
    parser.add_argument(
        "--val_check_steps",
        type=int,
        default=50,
        help="Steps between validation checks.",
    )
    parser.add_argument(
        "--early_stop_patience_steps",
        type=int,
        default=5,
        help="Patience for early stopping. -1 to disable.",
    )
    parser.add_argument("--random_seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--val_size",
        type=int,
        default=0,
        help="Validation size for nf.fit (e.g., number of steps from end of each series). If 0, uses h.",
    )
    # parser.add_argument("--learning_rate_ft", type=float, default=1e-4, help="Learning rate for fine-tuning.") # Removed fine-tuning args
    # val_size_ft argument is now removed.

    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(MODEL_DIR, "nbeatsx_training_pooled.log")),
            logging.StreamHandler(),
        ],
        force=True,  # Override any existing logger configurations
    )

    # Convert string list/list-of-lists arguments from string to Python objects
    # This is a simplified eval; for production, consider ast.literal_eval or more robust parsing
    try:
        args.n_blocks = eval(args.n_blocks)
        args.mlp_units = eval(args.mlp_units)
        args.stack_types = eval(args.stack_types)
    except Exception as e:
        logger.error(
            f"Error parsing model architecture arguments (n_blocks, mlp_units, stack_types): {e}"
        )
        logger.error(
            "Please ensure they are Python-compatible list strings, e.g., [1,1,1] or [['relu'],['relu']]"
        )
        exit(1)

    # Run the main process
    # Note: This script doesn't actually run due to no data access in the agent.
    # This is a structural setup.
    # To run locally:
    # 1. Ensure data files are in the `data/` directory as per paths.
    # 2. Install neuralforecast: `pip install neuralforecast` (or `neuralforecast[auto]` for all dependencies)
    # 3. Run: `python src/nbeatsx/train_pooled.py --max_steps 10 --val_check_steps 2 --early_stop_patience_steps -1` (for a quick test run)

    main(args)
