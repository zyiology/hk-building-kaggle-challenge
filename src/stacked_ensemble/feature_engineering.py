"""
Feature engineering for cooling load prediction.
"""

import pandas as pd
import numpy as np
from ..config import Config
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
    "is_cyclone": "is_cyclone",
}


def get_feature_sets(df_columns: list[str]) -> tuple[list[str], list[str]]:
    """
    Separates features into time-based and exogenous sets.

    Args:
        df_columns (list[str]): List of all feature columns.

    Returns:
        tuple[list[str], list[str]]: A tuple containing two lists:
                                     - time_features
                                     - exo_features
    """
    time_features = [
        col for col in df_columns if "lag" in col or "roll" in col or "hour" in col or "day" in col or "week" in col or "month" in col or "year" in col or "quarter" in col or "is_" in col
    ]
    exo_features = [
        col for col in df_columns if col not in time_features and col != Config.TARGET_COL
    ]
    
    # Ensure building_id is not in either list, but handle its presence for categorical encoding
    if Config.BUILDING_ID_COL in time_features:
        time_features.remove(Config.BUILDING_ID_COL)
    if Config.BUILDING_ID_COL in exo_features:
        exo_features.remove(Config.BUILDING_ID_COL)

    # Add building_id back to both as it's needed for model training context
    time_features.append(Config.BUILDING_ID_COL)
    exo_features.append(Config.BUILDING_ID_COL)

    return time_features, exo_features


def engineer_features(
    df: pd.DataFrame,
    weather_col_config: dict = DEFAULT_WEATHER_COL_CONFIG,
    only_engineer_last_row: bool = False,
) -> pd.DataFrame:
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
        only_engineer_last_row (bool, optional): If True, only engineer features for the last row.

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
        df_eng.loc[last_idx, "is_weekend"] = last_idx.dayofweek in [
            5,
            6,
        ]

        # Cyclical time features
        df_eng.loc[last_idx, "hour_cos"] = np.cos(2 * np.pi * last_idx.hour / 24)
        df_eng.loc[last_idx, "month_sin"] = np.sin(2 * np.pi * last_idx.month / 12)
        df_eng.loc[last_idx, "day_sin"] = np.sin(2 * np.pi * last_idx.day_of_year / 365)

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
            lags = [1, 2, 3, 24, 48, 72, 168]  # 41, 42, 57, 58, 97]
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
        df_eng["day_before_holiday"] = (
            df_eng["day_before_holiday"].astype(bool).astype("category")
        )
        df_eng["is_public_holiday"] = df_eng["is_public_holiday"].astype("category")
        df_eng["hour_of_day"] = df_eng.index.hour.astype(int).astype("category")
        df_eng["day_of_week"] = df_eng.index.dayofweek.astype(int).astype("category")
        df_eng["month"] = df_eng.index.month.astype(int).astype("category")
        df_eng["week_of_year"] = (
            df_eng.index.isocalendar().week.astype(int).astype("category")
        )

    else:
        # Original logic for engineering features on the entire DataFrame
        # 1. Time Features
        df_eng["hour_of_day"] = df_eng.index.hour
        df_eng["day_of_week"] = df_eng.index.dayofweek
        df_eng["month"] = df_eng.index.month
        df_eng["day_of_year"] = df_eng.index.dayofyear
        df_eng["is_weekend"] = df_eng["day_of_week"].isin([5, 6]).astype("category")

        # Cyclical time features
        df_eng["hour_sin"] = np.sin(2 * np.pi * df_eng["hour_of_day"] / 24)
        df_eng["hour_cos"] = np.cos(2 * np.pi * df_eng.index.hour / 24)
        df_eng["month_sin"] = np.sin(2 * np.pi * df_eng["month"] / 12)
        df_eng["month_cos"] = np.cos(2 * np.pi * df_eng["month"] / 12)
        df_eng["day_of_week_sin"] = np.sin(2 * np.pi * df_eng["day_of_week"] / 7)
        df_eng["day_of_week_cos"] = np.cos(2 * np.pi * df_eng["day_of_week"] / 7)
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
        # df_eng["hour_of_day"] = df_eng["hour_of_day"].astype("category")
        # df_eng["day_of_week"] = df_eng["day_of_week"].astype("category")
        # df_eng["month"] = df_eng["month"].astype("category")

        # 2. Lag Features (total_cooling_load)
        target_col = Config.TARGET_COL
        if target_col in df_eng.columns:
            # Lags around key periods (1h, 24h, 1 week)
            lags = [
                1,
                2,
                3,  # core short-term
                24,
                48,
                72,
                168,  # daily/weekly seasonality
                # 41,
                # 42,
                # 57,
                # 58,  # recurring multi-day
                # 97,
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
            df_eng[f"{temp_col}_sq"] = df_eng[temp_col] ** 2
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

            if "is_working_hour" in df_eng.columns:
                df_eng[f"{humidity_col}_x_is_working_hour"] = (
                    df_eng[humidity_col] * df_eng["is_working_hour"]
                )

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
            df_eng[f"{global_solar_col}_x_hour_sin"] = (
                df_eng[global_solar_col] * df_eng["hour_sin"]
            )

        if direct_solar_col and direct_solar_col in df_eng.columns:
            if direct_solar_col not in weather_features_to_lag:
                weather_features_to_lag.append(direct_solar_col)
            # df_eng[f"{direct_solar_col}_sq"] = df_eng[direct_solar_col] ** 2

            # Interaction with hour of day
            df_eng[f"{direct_solar_col}_x_hour_sin"] = (
                df_eng[direct_solar_col] * df_eng["hour_sin"]
            )

        if wind_speed_col and wind_speed_col in df_eng.columns:
            # Interaction with is_working_hour
            if "is_working_hour" in df_eng.columns:
                df_eng[f"{wind_speed_col}_x_is_working_hour"] = (
                    df_eng[wind_speed_col] * df_eng["is_working_hour"]
                )

        if rainfall_col and rainfall_col in df_eng.columns:
            if "is_working_hour" in df_eng.columns:
                df_eng[f"{rainfall_col}_x_is_working_hour"] = (
                    df_eng[rainfall_col] * df_eng["is_working_hour"]
                )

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
                df_eng["is_public_holiday"]
                .shift(-1)
                .fillna(0)
                .astype(bool)
                .astype("category")
            )
            enforce_category_type(df_eng, "is_public_holiday")
            # df_eng["day_after_holiday"] = (
            #     df_eng["is_public_holiday"].shift(1).fillna(0).astype("category")
            # )

        df_eng["hour_of_day"] = df_eng.index.hour.astype(int).astype("category")
        df_eng["day_of_week"] = df_eng.index.dayofweek.astype(int).astype("category")
        df_eng["month"] = df_eng.index.month.astype(int).astype("category")
        df_eng["week_of_year"] = (
            df_eng.index.isocalendar().week.astype(int).astype("category")
        )

    # if building_id is a column, convert it to categorical
    if "building_id" in df_eng.columns:
        enforce_category_type(df_eng, "building_id")
    enforce_category_type(df_eng, "is_working_hour")

    return df_eng


def enforce_category_type(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """
    Ensure a column is of type 'category'. If it doesn't exist, raise an error.
    Args:
        df (pd.DataFrame): The DataFrame to modify.
        column (str): The column to ensure is of type 'category'.
    Returns:
        pd.DataFrame: The modified DataFrame with the specified column as 'category'.
    """
    if column not in df.columns:
        raise ValueError(f"Column '{column}' not found in DataFrame.")

    current_dtype = df[column].dtype.name
    if current_dtype != "category":
        df[column] = df[column].astype("category")
        logger.info(
            f"Column '{column}' converted from {current_dtype} to 'category' type."
        )

    return df