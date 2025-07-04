"""
Refactored feature engineering for cooling load prediction.
"""

import pandas as pd
import numpy as np
from src.config import Config
import logging
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Encapsulates feature engineering logic for cooling load prediction.

    This class is designed to handle feature creation for both a full historical
    DataFrame and for a single new row of data (as used in autoregressive prediction),
    ensuring consistent dtypes and feature sets.
    """

    DEFAULT_WEATHER_COL_CONFIG = {
        "temperature": "temperature",
        "humidity": "humidity",
        "global_solar_rad": "global_solar_rad",
        "direct_solar_rad": "direct_solar_rad",
        "diffuse_solar_rad": "diffuse_solar_rad",
        "wind_speed": "wind_speed",
        "rainfall_daily": "rainfall_daily",
        "dewpoint_temp_daily": "dewpoint_temp_daily",
        "is_cyclone": "is_cyclone",
    }

    def __init__(self, weather_col_config: Optional[Dict[str, str]] = None):
        """
        Initializes the FeatureEngineer.

        Args:
            weather_col_config (dict, optional): A dictionary mapping generic weather
                                                 feature names to actual column names.
                                                 If None, uses default names.
        """
        self.weather_col_config = (
            weather_col_config
            if weather_col_config
            else self.DEFAULT_WEATHER_COL_CONFIG
        )
        self.target_col = Config.TARGET_COL
        self._weather_features_to_lag = []

    def transform(self, df: pd.DataFrame, only_last_row: bool = False) -> pd.DataFrame:
        """
        Applies feature engineering to the DataFrame.

        Args:
            df (pd.DataFrame): Input DataFrame with a DatetimeIndex.
            only_last_row (bool): If True, engineers features only for the last row.

        Returns:
            pd.DataFrame: DataFrame with engineered features.
        """
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("Input DataFrame must have a DatetimeIndex.")

        df_eng = df.copy()

        if only_last_row:
            df_eng = self._engineer_last_row(df_eng)
        else:
            df_eng = self._engineer_full_df(df_eng)

        return self._set_final_dtypes(df_eng)

    def _engineer_full_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineers features for the entire DataFrame using vectorized operations."""
        df = self._add_time_features(df)
        df = self._add_occupancy_features(df)
        df = self._add_lag_features(df)
        df = self._add_rolling_stats_features(df)
        df = self._add_weather_features(df)
        df = self._add_holiday_features(df)
        return df

    def _engineer_last_row(self, df: pd.DataFrame) -> pd.DataFrame:
        """Engineers features for only the last row of the DataFrame."""
        if len(df) < 2:
            # Not enough data for lags/rolling, fall back to full engineering
            # which will handle NaNs appropriately.
            return self._engineer_full_df(df)

        last_idx = df.index[-1]

        # 1. Time Features
        df.loc[last_idx, "hour_of_day"] = last_idx.hour
        df.loc[last_idx, "day_of_week"] = last_idx.dayofweek
        df.loc[last_idx, "month"] = last_idx.month
        df.loc[last_idx, "day_of_year"] = last_idx.dayofyear
        df.loc[last_idx, "week_of_year"] = last_idx.isocalendar().week
        df.loc[last_idx, "hour_cos"] = np.cos(2 * np.pi * last_idx.hour / 24)
        df.loc[last_idx, "month_sin"] = np.sin(2 * np.pi * last_idx.month / 12)
        df.loc[last_idx, "day_sin"] = np.sin(2 * np.pi * last_idx.day_of_year / 365)

        # 2. Occupancy Features
        is_weekday = last_idx.dayofweek not in [5, 6]
        is_workhour = (last_idx.hour >= 8) & (last_idx.hour <= 17)
        if "is_public_holiday" in df.columns:
            is_not_holiday = df.loc[last_idx, "is_public_holiday"] == 0
            df.loc[last_idx, "is_working_hour"] = (
                is_weekday & is_workhour & is_not_holiday
            )
        else:
            df.loc[last_idx, "is_working_hour"] = is_weekday & is_workhour
        df.loc[last_idx, "is_weekend"] = not is_weekday

        # 3. Lag Features
        if self.target_col in df.columns:
            lags = [1, 2, 3, 24, 48, 72, 168]
            for lag in lags:
                if len(df) > lag:
                    df.loc[last_idx, f"{self.target_col}_lag_{lag}h"] = df[
                        self.target_col
                    ].iloc[-1 - lag]

        # 4. Rolling Stats
        if self.target_col in df.columns:
            windows = [3, 24, 48, 168]
            for window in windows:
                if len(df) > window:
                    past_data = df[self.target_col].iloc[-1 - window : -1]
                    df.loc[last_idx, f"{self.target_col}_roll_mean_{window}h"] = (
                        past_data.mean()
                    )
                    df.loc[last_idx, f"{self.target_col}_roll_max_{window}h"] = (
                        past_data.max()
                    )

        # 5. Weather Features
        df = self._add_weather_features(df, only_last_row=True)

        # 6. Holiday Features
        if "is_public_holiday" in df.columns:
            near_holiday_sum = (
                df["is_public_holiday"]
                .rolling(window=3, center=True, min_periods=1)
                .sum()
                .iloc[-1]
            )
            df.loc[last_idx, "is_near_holiday"] = near_holiday_sum > 0
            df.loc[last_idx, "day_before_holiday"] = (
                df["is_public_holiday"].shift(-1).fillna(0).iloc[-1]
            )

        return df

    def _add_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds time-based features."""
        idx = df.index
        if not isinstance(idx, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be a DatetimeIndex.")
        df["hour_of_day"] = idx.hour
        df["day_of_week"] = idx.dayofweek
        df["month"] = idx.month
        df["day_of_year"] = idx.dayofyear
        df["week_of_year"] = idx.isocalendar().week
        df["is_weekend"] = df["day_of_week"].isin([5, 6])

        # Cyclical
        df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
        df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
        df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
        df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)
        df["day_sin"] = np.sin(2 * np.pi * df["day_of_year"] / 365)
        return df

    def _add_occupancy_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds occupancy-related features."""
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("DataFrame index must be a DatetimeIndex.")
        is_weekday = ~df.index.dayofweek.isin([5, 6])
        is_workhour = (df.index.hour >= 8) & (df.index.hour <= 17)

        if "is_public_holiday" in df.columns:
            is_not_holiday = df["is_public_holiday"] == 0
            df["is_working_hour"] = is_weekday & is_workhour & is_not_holiday
        else:
            df["is_working_hour"] = is_weekday & is_workhour
        return df

    def _add_lag_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds lag features for the target variable."""
        if self.target_col not in df.columns:
            logger.warning(f"Target '{self.target_col}' not in df. Skipping lags.")
            return df

        lags = [1, 2, 3, 24, 48, 72, 168]
        for lag in lags:
            df[f"{self.target_col}_lag_{lag}h"] = df[self.target_col].shift(lag)
        return df

    def _add_rolling_stats_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds rolling window statistics for the target variable."""
        if self.target_col not in df.columns:
            logger.warning(
                f"Target '{self.target_col}' not in df. Skipping rolling stats."
            )
            return df

        windows = [3, 24, 48, 168]
        for window in windows:
            # Shift(1) to prevent data leakage
            series = (
                df[self.target_col]
                .rolling(window=window, min_periods=1)
                .mean()
                .shift(1)
            )
            df[f"{self.target_col}_roll_mean_{window}h"] = series

            series = (
                df[self.target_col].rolling(window=window, min_periods=1).max().shift(1)
            )
            df[f"{self.target_col}_roll_max_{window}h"] = series
        return df

    def _add_weather_features(
        self, df: pd.DataFrame, only_last_row: bool = False
    ) -> pd.DataFrame:
        """Adds weather-based features and interactions."""

        def get_col(name):
            return self.weather_col_config.get(name)

        interactions = [
            ("temperature", "humidity"),
            ("temperature", "month_sin"),
            ("temperature", "is_working_hour"),
            ("diffuse_solar_rad", "is_working_hour"),
            ("wind_speed", "is_working_hour"),
            ("dewpoint_temp_daily", "is_working_hour"),
            ("global_solar_rad", "hour_sin"),
            ("direct_solar_rad", "hour_sin"),
        ]

        for col1_generic, col2_generic in interactions:
            col1 = get_col(col1_generic) or col1_generic
            col2 = get_col(col2_generic) or col2_generic

            if col1 in df.columns and col2 in df.columns:
                interaction_col_name = f"{col1}_x_{col2}"
                if only_last_row:
                    last_idx = df.index[-1]
                    df.loc[last_idx, interaction_col_name] = (
                        df.loc[last_idx, col1] * df.loc[last_idx, col2]  # type: ignore
                    )
                else:
                    df[interaction_col_name] = df[col1] * df[col2]

        # Lagged weather features
        weather_cols_to_lag = [
            "temperature",
            "humidity",
            "diffuse_solar_rad",
            "global_solar_rad",
            "direct_solar_rad",
        ]
        for generic_name in weather_cols_to_lag:
            col_name = self.weather_col_config.get(generic_name)
            if col_name and col_name in df.columns:
                for lag in [2, 3, 12]:
                    lag_col_name = f"{col_name}_lag_{lag}h"
                    if only_last_row:
                        if len(df) > lag:
                            df.loc[df.index[-1], lag_col_name] = df[col_name].iloc[
                                -1 - lag
                            ]
                    else:
                        df[lag_col_name] = df[col_name].shift(lag)
        return df

    def _add_holiday_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Adds holiday-related features."""
        if "is_public_holiday" in df.columns:
            df["is_near_holiday"] = (
                df["is_public_holiday"]
                .rolling(window=3, center=True, min_periods=1)
                .sum()
                > 0
            )
            df["day_before_holiday"] = df["is_public_holiday"].shift(-1).fillna(0)
        return df

    def _set_final_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Ensures all engineered columns have the correct, final data type.
        This is crucial for consistency and preventing model errors.
        """
        # Define the target type for each column that needs to be categorical.
        # The key is the column name, the value is the base type to cast to
        # *before* making it a category (e.g., float -> int -> category).
        categorical_map = {
            "hour_of_day": "int",
            "day_of_week": "int",
            "month": "int",
            "week_of_year": "int",
            "is_weekend": "bool",
            "is_working_hour": "bool",
            "is_public_holiday": "bool",
            "is_near_holiday": "bool",
            "day_before_holiday": "bool",
        }

        if "building_id" in df.columns:
            categorical_map["building_id"] = "str"

        for col, base_type in categorical_map.items():
            if col in df.columns:
                # Fill NaNs before type casting to avoid errors, e.g. with int
                if df[col].isnull().any():
                    if base_type in ["int", "bool"]:
                        # For boolean, 0/1 is fine. For others, 0 might be a valid category.
                        # Using a distinct value like -1 for missing numerical categories
                        # might be better, but 0 is a simple, often safe default.
                        fill_value = 0
                        if base_type == "int" and df[col].min() == 0:
                            fill_value = -1  # Avoid collision if 0 is a real category
                        df[col] = df[col].fillna(fill_value)
                    else:
                        df[col] = df[col].fillna("missing")

                try:
                    df[col] = df[col].astype(base_type).astype("category")  # type: ignore
                except Exception as e:
                    logger.error(
                        f"Could not convert '{col}' to category with base type '{base_type}': {e}"
                    )
                    # Fallback to direct category conversion if intermediate cast fails
                    df[col] = df[col].astype("category")

        return df
