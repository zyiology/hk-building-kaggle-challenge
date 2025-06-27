"""
Feature engineering for cooling load prediction.
"""

import pandas as pd
import numpy as np
from src.config import Config
import nixtla
import logging

logger = logging.getLogger(__name__)


DEFAULT_WEATHER_COL_CONFIG = {
    "temperature": "temperature",
    "humidity": "humidity",
    "global_solar_rad": "global_solar_rad",
    "direct_solar_rad": "direct_solar_rad",
    "diffuse_solar_rad": "diffuse_solar_rad",
    # "wind_direction": "wind_direction",
    "wind_speed": "wind_speed",
    "rainfall_daily": "rainfall_daily",
    "dewpoint_temp_daily": "dewpoint_temp_daily",
}


def engineer_features(
    df: pd.DataFrame,
    weather_col_config: dict = DEFAULT_WEATHER_COL_CONFIG,
    only_engineer_last_row: bool = False,
    timegpt_df: pd.DataFrame | None = None,
    timegpt_start_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """
    Engineers features for the cooling load prediction model. If timegpt_df is modified, then will
    return the new timegpt_df. If not, will return None.

    Args:
        df (pd.DataFrame): Input DataFrame, expected to be the output of
                           data_preprocessing.py. It should have a DatetimeIndex,
                           'total_cooling_load', 'is_public_holiday', and weather columns.
        weather_col_config (dict, optional): A dictionary mapping generic weather
                                             feature names (e.g., 'temperature',
                                             'humidity', 'solar_radiation') to actual
                                             column names in the input df.
                                             If None, assumes standard names:
                                             'temperature', 'humidity', 'solar_radiation'.

    Returns:
        pd.DataFrame: DataFrame with original columns plus engineered features.
    """
    df_eng = df.copy()

    temp_col = weather_col_config.get("temperature")
    humidity_col = weather_col_config.get("humidity")
    global_solar_col = weather_col_config.get("global_solar_rad")
    direct_solar_col = weather_col_config.get("direct_solar_rad")
    diffuse_solar_col = weather_col_config.get("diffuse_solar_rad")
    # wind_direction_col = weather_col_config.get("wind_direction")
    wind_speed_col = weather_col_config.get("wind_speed")
    rainfall_col = weather_col_config.get("rainfall_daily")
    dewpoint_temp_col = weather_col_config.get("dewpoint_temp_daily")

    if not isinstance(df_eng.index, pd.DatetimeIndex):
        raise ValueError(
            "Input DataFrame must have a DatetimeIndex. "
            "Please ensure it is the output of data_preprocessing.py."
        )

    if only_engineer_last_row and len(df_eng) > 1:
        last_idx = df_eng.index[-1]

        # 1. Time Features
        df_eng.loc[last_idx, "hour_of_day"] = last_idx.hour
        df_eng.loc[last_idx, "day_of_week"] = last_idx.dayofweek
        df_eng.loc[last_idx, "month"] = last_idx.month
        df_eng.loc[last_idx, "day_of_year"] = last_idx.dayofyear
        df_eng.loc[last_idx, "week_of_year"] = last_idx.isocalendar().week
        df_eng.loc[last_idx, "is_weekend"] = df_eng.loc[last_idx, "day_of_week"] in [
            5,
            6,
        ]

        # Cyclical time features
        df_eng.loc[last_idx, "hour_cos"] = np.cos(
            2 * np.pi * df_eng.loc[last_idx, "hour_of_day"] / 24  # type: ignore
        )
        df_eng.loc[last_idx, "month_sin"] = np.sin(
            2 * np.pi * df_eng.loc[last_idx, "month"] / 12  # type: ignore
        )
        df_eng.loc[last_idx, "day_sin"] = np.sin(
            2 * np.pi * df_eng.loc[last_idx, "day_of_year"] / 365  # type: ignore
        )

        # 1a. Occupancy-based features
        is_weekday = last_idx.dayofweek not in [5, 6]
        is_workhour = (last_idx.hour >= 8) & (last_idx.hour <= 17)
        if "is_public_holiday" in df_eng.columns:
            is_not_holiday = df_eng.loc[last_idx, "is_public_holiday"] == 0
            df_eng.loc[last_idx, "is_working_hour"] = (
                is_weekday & is_workhour & is_not_holiday
            )
        else:
            df_eng.loc[last_idx, "is_working_hour"] = is_weekday & is_workhour

        # 2. Lag Features (total_cooling_load)
        target_col = Config.TARGET_COL
        if target_col in df_eng.columns:
            lags = [1, 2, 3, 24, 168, 41, 42, 57, 58, 97]
            for lag in lags:
                if len(df_eng) > lag:
                    df_eng.loc[last_idx, f"{target_col}_lag_{lag}h"] = df_eng[
                        target_col
                    ].iloc[-1 - lag]

        # 3. Rolling Statistics (total_cooling_load)
        if target_col in df_eng.columns:
            rolling_windows = [3, 24, 48, 168]
            for window in rolling_windows:
                if len(df_eng) > window:
                    # shift(1) to use past data, so we slice up to the element before the last one
                    past_data = df_eng[target_col].iloc[-1 - window : -1]
                    df_eng.loc[last_idx, f"{target_col}_roll_mean_{window}h"] = (
                        past_data.mean()
                    )
                    df_eng.loc[last_idx, f"{target_col}_roll_max_{window}h"] = (
                        past_data.max()
                    )

        # 4. Weather Features & Interactions
        weather_features_to_lag = []
        if temp_col and temp_col in df_eng.columns:
            weather_features_to_lag.append(temp_col)
            if humidity_col and humidity_col in df_eng.columns:
                df_eng.loc[last_idx, f"{temp_col}_x_{humidity_col}"] = (
                    df_eng.loc[last_idx, temp_col] * df_eng.loc[last_idx, humidity_col]  # type: ignore
                )
            df_eng.loc[last_idx, f"{temp_col}_x_month_sin"] = (
                df_eng.loc[last_idx, temp_col] * df_eng.loc[last_idx, "month_sin"]  # type: ignore
            )
            if "is_working_hour" in df_eng.columns:
                df_eng.loc[last_idx, f"{temp_col}_x_is_working_hour"] = (
                    df_eng.loc[last_idx, temp_col]
                    * df_eng.loc[last_idx, "is_working_hour"]  # type: ignore
                )

        if (
            humidity_col
            and humidity_col in df_eng.columns
            and humidity_col not in weather_features_to_lag
        ):
            weather_features_to_lag.append(humidity_col)

        if diffuse_solar_col and diffuse_solar_col in df_eng.columns:
            if diffuse_solar_col not in weather_features_to_lag:
                weather_features_to_lag.append(diffuse_solar_col)
            if "is_working_hour" in df_eng.columns:
                df_eng.loc[last_idx, f"{diffuse_solar_col}_x_is_working_hour"] = (
                    df_eng.loc[last_idx, diffuse_solar_col]
                    * df_eng.loc[last_idx, "is_working_hour"]  # type: ignore
                )

        if (
            global_solar_col
            and global_solar_col in df_eng.columns
            and global_solar_col not in weather_features_to_lag
        ):
            weather_features_to_lag.append(global_solar_col)

        if (
            direct_solar_col
            and direct_solar_col in df_eng.columns
            and direct_solar_col not in weather_features_to_lag
        ):
            weather_features_to_lag.append(direct_solar_col)

        if (
            wind_speed_col
            and wind_speed_col in df_eng.columns
            and "is_working_hour" in df_eng.columns
        ):
            df_eng.loc[last_idx, f"{wind_speed_col}_x_is_working_hour"] = (
                df_eng.loc[last_idx, wind_speed_col]
                * df_eng.loc[last_idx, "is_working_hour"]  # type: ignore
            )

        if (
            dewpoint_temp_col
            and dewpoint_temp_col in df_eng.columns
            and "is_working_hour" in df_eng.columns
        ):
            df_eng.loc[last_idx, f"{dewpoint_temp_col}_x_is_working_hour"] = (
                df_eng.loc[last_idx, dewpoint_temp_col]
                * df_eng.loc[last_idx, "is_working_hour"]  # type: ignore
            )

        # Lagged weather features
        for weather_feature_name in weather_features_to_lag:
            for lag in [2, 3, 12]:
                if len(df_eng) > lag:
                    df_eng.loc[last_idx, f"{weather_feature_name}_lag_{lag}h"] = df_eng[
                        weather_feature_name
                    ].iloc[-1 - lag]

        # 5. Holiday Encoding
        if "is_public_holiday" in df_eng.columns:
            # .iloc[-1] will get the last value, which corresponds to the last timestamp
            near_holiday_sum = (
                df_eng["is_public_holiday"]
                .rolling(window=3, center=True, min_periods=1)
                .sum()
                .iloc[-1]
            )
            df_eng.loc[last_idx, "is_near_holiday"] = near_holiday_sum > 0
            # shift(-1) on the last element results in NaN, so we fill with 0
            df_eng.loc[last_idx, "day_before_holiday"] = (
                df_eng["is_public_holiday"].shift(-1).fillna(0).iloc[-1]
            )

        df_eng["is_working_hour"] = df_eng["is_working_hour"].astype("category")
        df_eng["is_weekend"] = df_eng["is_weekend"].astype("category")
        df_eng["is_near_holiday"] = df_eng["is_near_holiday"].astype("category")

    else:
        # Original logic for engineering features on the entire DataFrame
        # 1. Time Features
        df_eng["hour_of_day"] = df_eng.index.hour
        df_eng["day_of_week"] = df_eng.index.dayofweek
        df_eng["month"] = df_eng.index.month
        df_eng["day_of_year"] = df_eng.index.dayofyear
        df_eng["week_of_year"] = df_eng.index.isocalendar().week.astype("category")
        df_eng["is_weekend"] = df_eng["day_of_week"].isin([5, 6]).astype("category")

        # Cyclical time features
        # df_eng["hour_sin"] = np.sin(2 * np.pi * df_eng["hour_of_day"] / 24)
        df_eng["hour_cos"] = np.cos(2 * np.pi * df_eng.index.hour / 24)
        df_eng["month_sin"] = np.sin(2 * np.pi * df_eng["month"] / 12)
        # df_eng["month_cos"] = np.cos(2 * np.pi * df_eng["month"] / 12)
        # df_eng["day_of_week_sin"] = np.sin(2 * np.pi * df_eng["day_of_week"] / 7)
        # df_eng["day_of_week_cos"] = np.cos(2 * np.pi * df_eng["day_of_week"] / 7)
        df_eng["day_sin"] = np.sin(2 * np.pi * df_eng["day_of_year"] / 365)

        # 1a. Occupancy-based features
        # Create a strong feature indicating if the building is likely occupied.
        # This helps the model learn the sharp drop-offs during non-operational hours.
        is_weekday = ~df_eng.index.dayofweek.isin([5, 6])
        # Assuming standard office hours (e.g., 8 AM to 5 PM)
        is_workhour = (df_eng.index.hour >= 8) & (df_eng.index.hour <= 17)
        if "is_public_holiday" in df_eng.columns:
            is_not_holiday = (
                df_eng["is_public_holiday"] == 0
                if "is_public_holiday" in df_eng.columns
                else True
            )
            df_eng["is_working_hour"] = is_weekday & is_workhour & is_not_holiday
        else:
            df_eng["is_working_hour"] = is_weekday & is_workhour

        # convert hour_of_day, day_of_week, month to categorical
        df_eng["hour_of_day"] = df_eng["hour_of_day"].astype("category")
        df_eng["day_of_week"] = df_eng["day_of_week"].astype("category")
        df_eng["month"] = df_eng["month"].astype("category")

        # 2. Lag Features (total_cooling_load)
        target_col = Config.TARGET_COL
        if target_col in df_eng.columns:
            # Lags around key periods (1h, 24h, 1 week)
            lags = [
                1,
                2,
                3,  # core short-term
                24,
                # 48,
                # 72,
                168,  # daily/weekly seasonality
                41,
                42,
                57,
                58,  # recurring multi-day
                97,
                # 98,
            ]  # recurring ~4-day
            for lag in lags:
                df_eng[f"{target_col}_lag_{lag}h"] = df_eng[target_col].shift(lag)
        else:
            print(
                f"Warning: Target column '{target_col}' not found. Skipping lag features for target."
            )

        # 3. Rolling Statistics (total_cooling_load)
        # Shift by 1 to ensure rolling window uses past data only (no data leakage)
        if target_col in df_eng.columns:
            rolling_windows = [3, 24, 48, 168]
            for window in rolling_windows:
                df_eng[f"{target_col}_roll_mean_{window}h"] = (
                    df_eng[target_col]
                    .rolling(window=window, min_periods=1)
                    .mean()
                    .shift(1)
                )
                # df_eng[f"{target_col}_roll_std_{window}h"] = (
                #     df_eng[target_col].rolling(window=window, min_periods=1).std().shift(1)
                # )
                # df_eng[f"{target_col}_roll_min_{window}h"] = (
                #     df_eng[target_col].rolling(window=window, min_periods=1).min().shift(1)
                # )
                df_eng[f"{target_col}_roll_max_{window}h"] = (
                    df_eng[target_col]
                    .rolling(window=window, min_periods=1)
                    .max()
                    .shift(1)
                )
        else:
            print(
                f"Warning: Target column '{target_col}' not found. Skipping rolling stats for target."
            )

        # 4. Weather Features & Interactions
        weather_features_to_lag = []
        if temp_col and temp_col in df_eng.columns:
            weather_features_to_lag.append(temp_col)
            # df_eng[f"{temp_col}_sq"] = df_eng[temp_col] ** 2
            # df_eng[f"{temp_col}_x_is_weekend"] = df_eng[temp_col] * df_eng["is_weekend"]
            if humidity_col and humidity_col in df_eng.columns:
                df_eng[f"{temp_col}_x_{humidity_col}"] = (
                    df_eng[temp_col] * df_eng[humidity_col]
                )

            # temperature x month_sin/cos
            df_eng[f"{temp_col}_x_month_sin"] = df_eng[temp_col] * df_eng["month_sin"]
            # df_eng[f"{temp_col}_x_month_cos"] = df_eng[temp_col] * df_eng["month_cos"]

            # temperature x is_working_hour
            if "is_working_hour" in df_eng.columns:
                df_eng[f"{temp_col}_x_is_working_hour"] = (
                    df_eng[temp_col] * df_eng["is_working_hour"]
                )

        if humidity_col and humidity_col in df_eng.columns:
            if humidity_col not in weather_features_to_lag:  # ensure not added twice
                weather_features_to_lag.append(humidity_col)

            # if "is_working_hour" in df_eng.columns:
            #     df_eng[f"{humidity_col}_x_is_working_hour"] = (
            #         df_eng[humidity_col] * df_eng["is_working_hour"]
            #     )

        if diffuse_solar_col and diffuse_solar_col in df_eng.columns:
            if diffuse_solar_col not in weather_features_to_lag:
                weather_features_to_lag.append(diffuse_solar_col)
            # df_eng[f"{diffuse_solar_col}_sq"] = df_eng[diffuse_solar_col] ** 2

            # df_eng[f"{diffuse_solar_col}_x_hour_sin"] = (
            #     df_eng[diffuse_solar_col] * df_eng["hour_sin"]
            # )

            if "is_working_hour" in df_eng.columns:
                df_eng[f"{diffuse_solar_col}_x_is_working_hour"] = (
                    df_eng[diffuse_solar_col] * df_eng["is_working_hour"]
                )

        if global_solar_col and global_solar_col in df_eng.columns:
            if global_solar_col not in weather_features_to_lag:
                weather_features_to_lag.append(global_solar_col)
            # df_eng[f"{global_solar_col}_sq"] = df_eng[global_solar_col] ** 2

            # Interaction with hour of day
            # df_eng[f"{global_solar_col}_x_hour_sin"] = (
            #     df_eng[global_solar_col] * df_eng["hour_sin"]
            # )

        if direct_solar_col and direct_solar_col in df_eng.columns:
            if direct_solar_col not in weather_features_to_lag:
                weather_features_to_lag.append(direct_solar_col)
            # df_eng[f"{direct_solar_col}_sq"] = df_eng[direct_solar_col] ** 2

            # Interaction with hour of day
            # df_eng[f"{direct_solar_col}_x_hour_sin"] = (
            #     df_eng[direct_solar_col] * df_eng["hour_sin"]
            # )

        if wind_speed_col and wind_speed_col in df_eng.columns:
            # Interaction with is_working_hour
            if "is_working_hour" in df_eng.columns:
                df_eng[f"{wind_speed_col}_x_is_working_hour"] = (
                    df_eng[wind_speed_col] * df_eng["is_working_hour"]
                )

        # if rainfall_col and rainfall_col in df_eng.columns:
        #     if "is_working_hour" in df_eng.columns:
        #         df_eng[f"{rainfall_col}_x_is_working_hour"] = (
        #             df_eng[rainfall_col] * df_eng["is_working_hour"]
        #         )

        if dewpoint_temp_col and dewpoint_temp_col in df_eng.columns:
            if "is_working_hour" in df_eng.columns:
                df_eng[f"{dewpoint_temp_col}_x_is_working_hour"] = (
                    df_eng[dewpoint_temp_col] * df_eng["is_working_hour"]
                )
        # if solar_col and solar_col in df_eng.columns:
        #     if solar_col not in weather_features_to_lag:
        #         weather_features_to_lag.append(solar_col)
        #     df_eng[f"{solar_col}_x_hour"] = df_eng[solar_col] * df_eng["hour_of_day"]

        # Lagged weather features
        for weather_feature_name in weather_features_to_lag:
            for lag in [2, 3, 12]:  # Common lags for weather influence
                df_eng[f"{weather_feature_name}_lag_{lag}h"] = df_eng[
                    weather_feature_name
                ].shift(lag)

        # 5. Holiday Encoding
        if "is_public_holiday" in df_eng.columns:
            # Flag if current day, previous, or next day is a holiday
            df_eng["is_near_holiday"] = (
                df_eng["is_public_holiday"]
                .rolling(window=3, center=True, min_periods=1)
                .sum()
                > 0
            ).astype("category")
            df_eng["day_before_holiday"] = (
                df_eng["is_public_holiday"].shift(-1).fillna(0).astype("category")
            )
            df_eng["is_public_holiday"] = df_eng["is_public_holiday"].astype("category")
            # df_eng["day_after_holiday"] = (
            #     df_eng["is_public_holiday"].shift(1).fillna(0).astype("category")
            # )

        # df_eng["is_working_hour"] = df_eng["is_working_hour"].astype("category")

    # 6. TimeGPT Prediction Feature
    # Generate a prediction using TimeGPT to use as a feature.
    # Feed in the whole timeseries and get a prediction for the next hour.
    if "timegpt_prediction" in df_eng.columns:
        if not pd.isna(df_eng["timegpt_prediction"].iloc[-1]):
            timegpt_df = None
            # already cached, no need to forecast
            pass
        else:
            if timegpt_df is None:
                raise ValueError(
                    "timegpt_df must be provided if 'timegpt_prediction' column is present "
                    " and the last value is NaN."
                )

            # check if index is a DatetimeIndex
            if not isinstance(df_eng.index, pd.DatetimeIndex):
                raise ValueError(
                    "Input DataFrame must have a DatetimeIndex for TimeGPT prediction."
                )

            # this should only happen when only_engineer_last_row is True, otherwise
            # all the values should have been cached already
            if only_engineer_last_row is False:
                raise ValueError(
                    "If 'only_engineer_last_row' is False, 'timegpt_prediction'"
                    " should not end with a NaN value. I already cached the predictions."
                )

            timegpt_df_changed = False

            # check if the timestamp exists in timegpt_df already,
            # if it does, then we can skip the prediction
            if df_eng.index[-1] not in timegpt_df.index:
                df_subset = df_eng[Config.TARGET_COL]
                df_subset = df_subset.ffill()  # fill NaN values
                if timegpt_start_date is not None:
                    # filter the DataFrame to only include rows after timegpt_start_date
                    df_subset = df_subset[df_subset.index >= timegpt_start_date]

                # remove the last row, you want to predict it
                df_subset = df_subset.iloc[:-1]

                # reset index, rename the index to 'ds' for TimeGPT
                df_subset = df_subset.reset_index()
                df_subset.rename(columns={"index": "ds"}, inplace=True)
                forecast_df = client.forecast(
                    df=df_subset,
                    h=24,
                    freq="h",
                    target_col=Config.TARGET_COL,
                )
                logger.info("Nixtla TimeGPT API forecast completed.")

                # for testing, generate a random forecast_df
                # forecast_df = pd.DataFrame(
                #     {
                #         "TimeGPT": [
                #             np.random.rand() * 24 + 50 for _ in range(24)
                #         ],  # Random values for testing
                #         "timestamp": [
                #             df_eng.index[-1] + pd.Timedelta(hours=i)
                #             for i in range(0, 24)
                #         ],
                #     },
                # )
                # forecast_df.set_index("timestamp", inplace=True)
                forecast_df.rename(
                    columns={"TimeGPT": "timegpt_prediction", "ds": "record_timestamp"},
                    inplace=True,
                )
                forecast_df.set_index("record_timestamp", inplace=True)

                # concatenate the timegpt_df with the forecast_df
                if timegpt_df.columns != forecast_df.columns:
                    raise ValueError(
                        "timegpt_df columns do not match forecast_df columns. "
                        "Ensure they are aligned."
                        f" timegpt_df columns: {timegpt_df.columns.tolist()}, "
                        f"forecast_df columns: {forecast_df.columns.tolist()}"
                    )

                timegpt_df = pd.concat([timegpt_df, forecast_df], axis=0)
                timegpt_df_changed = True

            # set last row's timegpt_prediction to the forecasted value
            df_eng.loc[df_eng.index[-1], "timegpt_prediction"] = timegpt_df.loc[
                df_eng.index[-1], "timegpt_prediction"
            ]
            if not timegpt_df_changed:
                timegpt_df = None

    else:
        if timegpt_df is not None:
            logger.warning(
                "Warning: 'timegpt_prediction' column not found in df_eng. "
                "Skipping TimeGPT prediction feature."
            )
        timegpt_df = None

    # if building_id is a column, convert it to categorical
    if "building_id" in df_eng.columns:
        df_eng["building_id"] = df_eng["building_id"].astype("category")

    return df_eng, timegpt_df


with open(".nixtla-api", "r") as f:
    api_key = f.read().strip()
client = nixtla.NixtlaClient(api_key=api_key)


def find_last_timestamp_after_7day_nan(df: pd.DataFrame) -> pd.Timestamp:
    """
    Finds the last timestamp in the DataFrame after which there are 7 consecutive NaN values.
    This is useful for determining when to stop predicting with TimeGPT.

    Args:
        df (pd.DataFrame): DataFrame with a DatetimeIndex and a column of interest.

    Returns:
        pd.Timestamp: The last timestamp after which there are 7 consecutive NaN values.
    """
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("DataFrame index must be a DatetimeIndex.")

    # Check for NaN values in the target column
    nan_mask = df[Config.TARGET_COL].isna()
    # Find the last index where there are 7 consecutive NaNs
    for i in range(len(nan_mask) - 6):
        if nan_mask[i : i + 7].all():
            return df.index[i + 6]  # Return the last timestamp of the 7 NaNs

    # If no such sequence found, return the first timestamp
    return df.index[0]


if __name__ == "__main__":
    pass
    # This block is for testing the script directly.
    # In a real scenario, this function would be imported and used by a training script.

    # print("--- Testing feature_engineering.py ---")
    # # Create a sample DataFrame similar to what data_preprocessing.py might output
    # start_date = "2024-01-01 00:00:00"
    # end_date = "2024-01-15 23:00:00"  # Extended for more robust lag/rolling checks
    # dt_index = pd.date_range(start_date, end_date, freq="H")

    # data = {
    #     "total_cooling_load": np.random.rand(len(dt_index)) * 100
    #     + np.sin(np.linspace(0, 20 * np.pi, len(dt_index))) * 20
    #     + 50,
    #     "temperature": np.random.rand(len(dt_index)) * 10
    #     + 15
    #     + np.cos(np.linspace(0, 10 * np.pi, len(dt_index))) * 5,
    #     "humidity": np.random.rand(len(dt_index)) * 20
    #     + 60
    #     - np.sin(np.linspace(0, 5 * np.pi, len(dt_index))) * 10,
    #     "solar_radiation": np.maximum(
    #         0,
    #         np.random.rand(len(dt_index))
    #         * 800
    #         * np.sin(np.linspace(0, 30 * np.pi, len(dt_index))),
    #     ),  # Ensure non-negative
    #     "is_public_holiday": np.random.choice([0, 1], size=len(dt_index), p=[0.9, 0.1]),
    # }
    # sample_df = pd.DataFrame(data, index=dt_index)

    # print("\nOriginal DataFrame head:")
    # print(sample_df.head(3))
    # print(f"Original DataFrame shape: {sample_df.shape}")

    # # Test with default weather column names
    # print("\n--- Test Case 1: Default Weather Column Names ---")
    # df_featured_default = engineer_features(sample_df.copy())
    # print("Featured DataFrame head (default weather columns):")
    # print(df_featured_default.head(3))
    # print(f"Featured DataFrame shape: {df_featured_default.shape}")
    # # print(f"Featured DataFrame columns: {df_featured_default.columns.tolist()}")

    # # Test with custom weather column names
    # print("\n--- Test Case 2: Custom Weather Column Names ---")
    # sample_df_custom_names = sample_df.rename(
    #     columns={
    #         "temperature": "AirTemp_KP",
    #         "humidity": "RelHum_KP",
    #         "solar_radiation": "SolarRad_KP",
    #     }
    # )
    # custom_weather_config = {
    #     "temperature": "AirTemp_KP",
    #     "humidity": "RelHum_KP",
    #     "solar_radiation": "SolarRad_KP",
    # }
    # df_featured_custom = engineer_features(
    #     sample_df_custom_names.copy(), weather_col_config=custom_weather_config
    # )
    # print("Featured DataFrame head (custom weather columns):")
    # print(df_featured_custom.head(3))
    # print(f"Featured DataFrame shape (custom): {df_featured_custom.shape}")
    # assert f"{custom_weather_config['temperature']}_sq" in df_featured_custom.columns
    # assert (
    #     f"{custom_weather_config['solar_radiation']}_x_hour"
    #     in df_featured_custom.columns
    # )

    # # Check for NaNs introduced by lags/rolling features (expected at the beginning)
    # print("\nNaN counts per column in featured DataFrame (default config):")
    # nan_counts = df_featured_default.isnull().sum()
    # print(nan_counts[nan_counts > 0])

    # print("\n--- Feature engineering test complete ---")
