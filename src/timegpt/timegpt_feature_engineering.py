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

# It's assumed that the data preprocessing functions are available.
# This might require adjusting the Python path or refactoring the project structure
# if this script is run as a standalone module.
from src.xgboost import data_preprocessing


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


def generate_timegpt_features(
    df: pd.DataFrame,
    building_id: str,
    target_col: str = "total_cooling_load",
    time_col: str = "record_timestamp",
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

    last_actual_data_ts = df[df[target_col].notna()].index.max()
    start_of_predictions_ts = df.index.min() + pd.Timedelta(days=7)

    all_forecasts = []

    # Create a date range for iteration
    prediction_days = pd.date_range(
        start=start_of_predictions_ts, end=last_actual_data_ts, freq="D"
    )

    for current_ts_start_of_day in tqdm(
        prediction_days, desc=f"Generating features for Building {building_id}"
    ):
        train_df = df.loc[: current_ts_start_of_day - pd.Timedelta(nanoseconds=1)]

        h = 24  # Predict the next 24 hours

        future_start = current_ts_start_of_day
        future_end = current_ts_start_of_day + pd.Timedelta(hours=h - 1)

        if future_end > df.index.max():
            print(
                f"Warning: Not enough future exogenous data for prediction at {future_start}. Stopping."
            )
            break

        # Prepare X_df for the forecast horizon
        X_df = (
            df.loc[future_start:future_end]
            .drop(columns=[target_col], errors="ignore")
            .reset_index()
        )

        try:
            forecast_df = client.forecast(
                df=train_df.reset_index(),
                X_df=X_df,
                h=h,
                freq="h",
                target_col=target_col,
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
        .drop_duplicates(subset=[time_col])
        .set_index(time_col)
    )

    return final_forecasts_df


def main():
    """Main function to run the feature generation process."""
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
    print(f"Starting feature generation for Building {building_id}...")

    # Load and preprocess data using existing project functions
    input_file = (
        f"data/cooling_load_calculated/Building_{building_id}_summary_table.csv"
    )
    print(f"Loading and preprocessing data from {input_file}...")
    df, _ = data_preprocessing.preprocess_data_building(input_file)
    df.index.name = "record_timestamp"
    df["total_cooling_load"] = df["total_cooling_load"].fillna(0)
    df = df.reset_index()

    # Generate features
    timegpt_features_df = generate_timegpt_features(df, building_id)

    if not timegpt_features_df.empty:
        # Save features
        output_dir = "data/features"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(
            output_dir, f"timegpt_features_building_{building_id}.csv"
        )
        timegpt_features_df.to_csv(output_path)
        print(f"TimeGPT features saved to {output_path}")


if __name__ == "__main__":
    main()
