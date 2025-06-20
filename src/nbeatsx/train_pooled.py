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
BASE_MODEL_FILENAME = "nbeatsx_base_model.pt"  # PyTorch model extension
MODEL_C_FINETUNED_FILENAME = "nbeatsx_model_c_finetuned.pt"
MODEL_D_FINETUNED_FILENAME = "nbeatsx_model_d_finetuned.pt"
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
    max_data_prep_date = "2025-01-31 23:00:00"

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

    # --- Phase 2: Base Model Training (A+B) ---
    logger.info("Phase 2: Base Model Training (Buildings A+B)")
    train_df_ab = df_all_long[
        df_all_long["unique_id"].isin(["A", "B"])
        & (
            df_all_long["ds"] <= pd.to_datetime("2024-12-31 23:00:00")
        )  # Training data up to end of 2024
    ].copy()

    # Filter static_df for A, B
    static_df_ab = (
        static_df[static_df["unique_id"].isin(["A", "B"])].copy()
        if not static_df.empty
        else None
    )

    if train_df_ab.empty:
        logger.error(
            "No training data for Buildings A+B. Skipping base model training."
        )
    else:
        logger.info(f"Training base model with {len(train_df_ab)} rows for A+B.")
        # Ensure 'y' is numeric and handle NaNs (NBEATSx might handle internal imputation for y based on scaler)
        train_df_ab["y"] = pd.to_numeric(train_df_ab["y"], errors="coerce")

        # drop NaNs in 'y' if any, as NBEATSx requires numeric y without NaNs
        train_df_ab = train_df_ab.dropna(subset=["y"])

        # For exogenous vars, NaNs should be filled (e.g. with 0 or mean) before passing to fit/predict.
        # data_preparation.py should have handled filling for exogenous vars.

        base_model_nbeatsx = NBEATSx(
            h=forecast_horizon,
            input_size=args.input_size,  # Autoregressive lookback
            futr_exog_list=futr_exog_list,
            hist_exog_list=hist_exog_list,
            stat_exog_list=stat_exog_list,
            n_blocks=args.n_blocks,  # Example: [1,1,1] for identity, trend, seasonality
            mlp_units=args.mlp_units,  # Example: [[512,512],[512,512],[512,512]]
            stack_types=args.stack_types,  # Example: ['identity','trend','seasonality']
            loss=RMSE(),  # type: ignore
            max_steps=args.max_steps,
            learning_rate=args.learning_rate,
            val_check_steps=args.val_check_steps,  # How often to check validation loss
            early_stop_patience_steps=args.early_stop_patience_steps,  # -1 to disable
            random_seed=args.random_seed,
        )

        nf_base = NeuralForecast(
            models=[base_model_nbeatsx],
            freq=args.freq,  # 'h' for hourly
        )

        # Fit the model
        # val_size: use last `forecast_horizon` steps of each series in train_df_ab for validation
        # Or, if we want a larger validation set, e.g. 2 * forecast_horizon
        validation_size = args.val_size if args.val_size > 0 else forecast_horizon

        nf_base.fit(df=train_df_ab, static_df=static_df_ab, val_size=validation_size)

        # Save the model (saves the entire NeuralForecast object, or individual models)
        # For simplicity, saving the whole object. Can also extract and save model state_dict.
        nf_base.save(path=os.path.join(MODEL_DIR, BASE_MODEL_FILENAME), overwrite=True)
        logger.info(
            f"Base N-BEATSx model saved to {os.path.join(MODEL_DIR, BASE_MODEL_FILENAME)}"
        )

    # --- Phase 3: Fine-tuning models (C & D) ---
    # Fine-tuning approach: Load base model, then continue training with data for C (or D)
    # This requires NeuralForecast's load and fit to support resuming/transfer learning.
    # Alternatively, train new models for C and D with same architecture.
    # For now, let's try the fine-tuning by fitting again.

    for building_id_ft, model_filename_ft, train_end_date_ft in [
        (
            "C",
            MODEL_C_FINETUNED_FILENAME,
            "2024-05-31 23:00:00",
        ),  # Train C up to end of May for June forecast
        (
            "D",
            MODEL_D_FINETUNED_FILENAME,
            "2024-05-31 23:00:00",
        ),  # Train D up to end of May for June forecast
    ]:
        logger.info(
            f"Phase 3: Fine-tuning N-BEATSx model for Building {building_id_ft}"
        )

        train_df_ft = df_all_long[
            (df_all_long["unique_id"] == building_id_ft)
            & (df_all_long["ds"] <= pd.to_datetime(train_end_date_ft))
        ].copy()

        static_df_ft = (
            static_df[static_df["unique_id"] == building_id_ft].copy()
            if not static_df.empty
            else None
        )

        if train_df_ft.empty:
            logger.warning(
                f"No training data for Building {building_id_ft}. Skipping fine-tuning. Will use base model if available."
            )
            # As a fallback, copy base model if it exists, so prediction phase can try to use it
            if os.path.exists(os.path.join(MODEL_DIR, BASE_MODEL_FILENAME)):
                import shutil

                shutil.copy(
                    os.path.join(MODEL_DIR, BASE_MODEL_FILENAME),
                    os.path.join(MODEL_DIR, model_filename_ft),
                )
            continue

        logger.info(
            f"Fine-tuning model for {building_id_ft} with {len(train_df_ft)} rows."
        )
        train_df_ft["y"] = pd.to_numeric(train_df_ft["y"], errors="coerce")
        train_df_ft = train_df_ft.dropna(subset=["y"])

        # Load the base model structure and weights for fine-tuning
        # Create a new NBEATSx instance with potentially different fine-tuning hyperparams
        # Then load weights from the base model.
        # Or, simpler: load the NeuralForecast object and fit again.
        # NeuralForecast's fit method on an existing object continues training.

        if not os.path.exists(os.path.join(MODEL_DIR, BASE_MODEL_FILENAME)):
            logger.error(
                f"Base model {BASE_MODEL_FILENAME} not found. Cannot fine-tune for {building_id_ft}."
            )
            continue

        nf_finetune = NeuralForecast.load(
            path=os.path.join(MODEL_DIR, BASE_MODEL_FILENAME)
        )

        # Potentially adjust learning rate for fine-tuning (e.g., make it smaller)
        # This requires accessing the model object within NeuralForecast and its optimizer.
        # For simplicity, we use the same hyperparams as base training or rely on new args for ft.
        # nf_finetune.models[0].learning_rate = args.learning_rate_ft

        # Update model list if needed (e.g., if we want to change specific model params for FT)
        # For now, assume we continue with the loaded model's params or they are globally set

        # validation_size_ft = (
        #     args.val_size_ft if args.val_size_ft > 0 else forecast_horizon
        # )

        # set validation_size_ft to 15% of the training data length
        validation_size_ft = (
            int(len(train_df_ft) * 0.15) if args.val_size_ft <= 0 else args.val_size_ft
        )

        nf_finetune.fit(
            df=train_df_ft, static_df=static_df_ft, val_size=validation_size_ft
        )

        nf_finetune.save(path=os.path.join(MODEL_DIR, model_filename_ft))
        logger.info(
            f"Fine-tuned N-BEATSx model for {building_id_ft} saved to {os.path.join(MODEL_DIR, model_filename_ft)}"
        )

    # --- Phase 4: Generating predictions ---
    logger.info("Phase 4: Generating predictions")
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

    building_forecast_configs = {
        "A": {"model_file": BASE_MODEL_FILENAME, "train_end": "2024-12-31 23:00:00"},
        "B": {"model_file": BASE_MODEL_FILENAME, "train_end": "2024-12-31 23:00:00"},
        "C": {
            "model_file": MODEL_C_FINETUNED_FILENAME,
            "train_end": "2024-05-31 23:00:00",
        },
        "D": {
            "model_file": MODEL_D_FINETUNED_FILENAME,
            "train_end": "2024-05-31 23:00:00",
        },
    }

    for building_id, config in building_forecast_configs.items():
        model_path = os.path.join(MODEL_DIR, config["model_file"])
        if not os.path.exists(model_path):
            logger.warning(
                f"Model for Building {building_id} ({config['model_file']}) not found. Skipping prediction."
            )
            continue

        logger.info(
            f"Generating predictions for Building {building_id} using {config['model_file']}"
        )
        nf_predict = NeuralForecast.load(path=model_path)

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

        try:
            # `predict` will forecast `h` steps starting from the end of the `df` provided,
            # or more precisely, it uses data up to the point of forecast for context.
            # It needs future values of futr_exog_list if they are used.
            # df_predict_segment already contains these future values.
            predictions_building = nf_predict.predict(
                df=df_predict_segment, static_df=static_df_predict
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
    parser.add_argument(
        "--val_size_ft",
        type=int,
        default=0,
        help="Validation size for fine-tuning. If 0, uses h.",
    )
    # parser.add_argument("--learning_rate_ft", type=float, default=1e-4, help="Learning rate for fine-tuning.")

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

    # main(args) # Commented out to prevent execution in subtask environment
    logger.info("Structure of train_pooled.py for N-BEATSx is defined.")
    logger.info(
        "To run locally, ensure data and dependencies are set up and uncomment main(args)."
    )
