"""
This script generates features using TimeGPT for a downstream XGBoost model.
It uses an expanding window approach to generate out-of-sample TimeGPT predictions
for a given building's cooling load.

Usage:
python -m src.timegpt.timegpt_feature_engineering --building A
"""

import argparse
import os
import pandas as pd
import nixtla
import numpy as np
from tqdm import tqdm
import logging

logger = logging.getLogger(__name__)

# if have time, could add holidays as exogenous features

# It's assumed that the data preprocessing functions are available.
# This might require adjusting the Python path or refactoring the project structure
# if this script is run as a standalone module.
# from src.xgboost import data_preprocessing
from src.stacked_xgboost import data_preprocessing_kaggle
from src.config import Config

OFFSET_TO_START_PREDICTION = pd.Timedelta(
    days=7
)  # Offset to start predictions after the first week


def get_nixtla_client():
    """Initializes and returns the Nixtla client, reading the API key from a file."""
    api_key_path = ".nixtla-api"
    if not os.path.exists(api_key_path):
        raise FileNotFoundError(
            f"Nixtla API key file not found at '{api_key_path}'. "
            "Please create this file and paste your API key in it."
        )
    with open(api_key_path, "r") as f:
        api_key = f.read().strip()
    return nixtla.NixtlaClient(api_key=api_key)


def check_for_nas(df: pd.DataFrame, target_col: str):
    """
    Check if there are any NaN values. If there are, return the index of the first non-NaN value.
    """


def generate_timegpt_features(
    df: pd.DataFrame,
    building_id: str,
    time_col: str = "record_timestamp",
    mock_run: bool = False,
):
    """
    Generates TimeGPT predictions as features using an expanding window approach.

    Args:
        df (pd.DataFrame): The input dataframe with timestamp, target, and exogenous features.
        building_id (str): The ID of the building (e.g., 'A', 'B').
        target_col (str): The name of the target variable column.
        time_col (str): The name of the time column.

    Returns:
        pd.DataFrame: A dataframe with the generated features.
    """
    client = get_nixtla_client()
    if not client:
        return pd.DataFrame()

    df[time_col] = pd.to_datetime(df[time_col])
    df = df.set_index(time_col)

    # extract the target column
    # if want to use exogenous features, change this to include them
    df = df[Config.TARGET_COL].to_frame()

    # fill small gaps via linear interpolation
    df.interpolate(method="linear", inplace=True, limit=3, limit_area="inside")

    first_actual_data_ts = df[df[Config.TARGET_COL].notna()].index.min()
    last_actual_data_ts = df[df[Config.TARGET_COL].notna()].index.max() + pd.Timedelta(
        days=1
    )
    start_of_predictions_ts = first_actual_data_ts + OFFSET_TO_START_PREDICTION

    all_forecasts = []

    # Create a date range for iteration
    prediction_days = pd.date_range(
        start=start_of_predictions_ts, end=last_actual_data_ts, freq="D"
    )

    for current_ts_start_of_day in tqdm(
        prediction_days, desc=f"Generating features for Building {building_id}"
    ):
        # ensure there's at least 21 days of data
        if current_ts_start_of_day < first_actual_data_ts + OFFSET_TO_START_PREDICTION:
            logger.info(
                f"Skipping {current_ts_start_of_day} as it is before the start of predictions."
            )
            continue

        train_df = df.loc[
            first_actual_data_ts : current_ts_start_of_day - pd.Timedelta(minutes=1)
        ]
        if train_df[Config.TARGET_COL].isna().any():
            ## SPECIAL CASE FOR DECEMBER - if it's after december, just ffill, should have enough data
            if current_ts_start_of_day > pd.Timestamp("2024-12-01"):
                train_df = train_df.ffill()
            else:
                # don't predict because timegpt cannot handle NaNs
                logger.info(
                    f"Skipping prediction for {current_ts_start_of_day} due to NaNs in training data."
                )

                # shift first day to next day without NaNs
                next_day = current_ts_start_of_day + pd.Timedelta(days=1)
                while (
                    next_day < last_actual_data_ts
                    and df.loc[next_day:next_day].isna().any().any()
                ):
                    next_day += pd.Timedelta(days=1)
                first_actual_data_ts = next_day

                continue

        h = 24  # Predict the next 24 hours

        future_start = current_ts_start_of_day
        future_end = current_ts_start_of_day + pd.Timedelta(hours=h - 1)

        # if future_end > df.index.max():
        #     print(
        #         f"Warning: Not enough future exogenous data for prediction at {future_start}. Stopping."
        #     )
        #     break

        # Prepare X_df for the forecast horizon
        X_df = (
            df.loc[future_start:future_end]
            .drop(columns=[Config.TARGET_COL], errors="ignore")
            .reset_index()
        )

        try:
            if mock_run:
                # before i try calling the actual API, let's just simulate the forecast
                forecast_df = pd.DataFrame(
                    {
                        time_col: pd.date_range(
                            start=future_start, periods=h, freq="h"
                        ),
                        "TimeGPT": np.random.uniform(
                            0, 100, size=h
                        ),  # Simulated predictions
                    }
                )
            else:
                forecast_df = client.forecast(
                    df=train_df.reset_index(),
                    X_df=X_df,
                    h=h,
                    freq="h",
                    target_col=Config.TARGET_COL,
                    time_col=time_col,
                )
                forecast_df["TimeGPT"] = forecast_df["TimeGPT"].clip(lower=0)

            all_forecasts.append(forecast_df)
        except Exception as e:
            print(f"Error during forecast at timestamp {future_start}: {e}")
            failed_forecast_df = pd.DataFrame(
                {
                    time_col: pd.date_range(start=future_start, periods=h, freq="h"),
                    "TimeGPT": np.nan,
                }
            )
            all_forecasts.append(failed_forecast_df)

    if not all_forecasts:
        print("No forecasts were generated.")
        return pd.DataFrame()

    final_forecasts_df = (
        pd.concat(all_forecasts)
        .rename(columns={"TimeGPT": "timegpt_prediction"})
        # .drop_duplicates(subset=[time_col])
        .set_index(time_col)
    )

    return final_forecasts_df


def main(building_id: str | None = None, mock_run: bool = False):
    """Main function to run the feature generation process."""

    if building_id is None:
        parser = argparse.ArgumentParser(
            description="Generate TimeGPT features for XGBoost model."
        )
        parser.add_argument(
            "--building",
            type=str,
            required=True,
            choices=["A", "B", "C", "D"],
            help="Building ID",
        )
        args = parser.parse_args()

        building_id = args.building

    if building_id not in ["A", "B", "C", "D"]:
        raise ValueError(
            f"Invalid building ID: {building_id}. Must be one of ['A', 'B', 'C', 'D']."
        )

    print(f"Starting feature generation for Building {building_id}...")

    # Load and preprocess data using existing project functions
    input_file = (
        f"data/cooling_load_calculated/Building_{building_id}_summary_table.csv"
    )
    print(f"Loading and preprocessing data from {input_file}...")
    df = data_preprocessing_kaggle.preprocess_data_building(input_file)
    df.index.name = "record_timestamp"
    # df[Config.TARGET_COL] = df[Config.TARGET_COL].fillna(0)
    df = df.reset_index()

    # Generate features
    timegpt_features_df = generate_timegpt_features(df, building_id, mock_run=mock_run)

    if not timegpt_features_df.empty:
        # Save features
        output_dir = "data/timegpt_cached"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir, f"timegpt_features_building_{building_id}.csv"
        )
        timegpt_features_df.to_csv(output_path)
        print(f"TimeGPT features saved to {output_path}")


if __name__ == "__main__":
    main(mock_run=False)
