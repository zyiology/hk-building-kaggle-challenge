import pandas as pd
import numpy as np
import logging
from src.config import Config

logger = logging.getLogger(__name__)

# Define file paths (assuming the script is run from the project root or paths are adjusted accordingly)
BUILDING_A_COOLING_LOAD_PATH = (
    "data/cooling_load_calculated/Building_A_summary_table.csv"
)

BUILDING_B_COOLING_LOAD_PATH = (
    "data/cooling_load_calculated/Building_B_summary_table.csv"
)
HOLIDAYS_PATH = "data/public_holidays_calendar.csv"
CYCLONE_PATH = "data/cyclone_data.csv"

# Weather data paths
AIR_TEMP_PATH = "data/hk_weather/air_temp_consolidated.csv"
HUMIDITY_PATH = "data/hk_weather/humidity_consolidated.csv"
INSOLATION_PATH = "data/hk_weather/insolation_consolidated.csv"
WIND_PATH = "data/hk_weather/wind_consolidated.csv"
DEWPOINT_PATH = "data/hk_weather/20250217-1027-daily_SHA_DEW_ALL.csv"
RAINFALL_PATH = "data/hk_weather/daily_SHA_RF_ALL.csv"

# Constants
# TARGET_WEATHER_STATION = (
#     "King's Park"  # Or another relevant station like 'HK Observatory'
# )


def load_building_data(file_path):
    """Loads and preprocesses cooling load data for the given Building."""
    df = pd.read_csv(file_path)
    df["record_timestamp"] = pd.to_datetime(
        df["record_timestamp"], format="%d/%m/%Y %H:%M"
    )

    # Select cooling load columns and sum them
    cooling_load_cols = [col for col in df.columns if "cooling_load" in col]
    df[Config.TARGET_COL] = df[cooling_load_cols].sum(axis=1)

    df = df[["record_timestamp", Config.TARGET_COL]]
    df = df.set_index("record_timestamp")

    # Resample to hourly, summing the load
    # df_hourly = df.resample("H").sum(min_count=1)

    # Resample to hourly, taking the mean
    # df_hourly = df.resample("H").mean()
    df_hourly = df.resample("h").agg({Config.TARGET_COL: "mean"}).dropna()

    return df_hourly


def load_weather_data(
    air_temp_path,
    humidity_path,
    insolation_path,
    wind_path,
    temp_station="Sha Tin",
    humidity_station="Sha Tin",
    insolation_station="King's Park",
    wind_station="Sha Tin",
):
    """Loads, preprocesses, and merges weather data from specified station."""

    # --- Temperature Data ---
    # Note: air_temp_consolidated.csv is large. Consider chunking or optimized reading if memory issues arise.
    try:
        df_temp = pd.read_csv(air_temp_path)
        df_temp["Date time"] = pd.to_datetime(df_temp["Date time"], format="%Y%m%d%H%M")
        df_temp = df_temp.rename(
            columns={
                "Date time": "timestamp",
                "Automatic Weather Station": "station",
                "Air Temperature(degree Celsius)": "temperature",
            }
        )
        if temp_station:
            df_temp = df_temp[df_temp["station"] == temp_station]
        df_temp = df_temp[["timestamp", "temperature"]].set_index("timestamp")
        # Drop duplicate timestamps to ensure uniqueness
        if df_temp.index.duplicated().any():
            dup_count = df_temp.index.duplicated().sum()
            logger.warning(
                f"Warning: Temperature data has {dup_count} duplicate timestamps, dropping duplicates."
            )
            df_temp = df_temp[~df_temp.index.duplicated(keep="first")]
    except FileNotFoundError:
        logger.info(f"Warning: Temperature data file not found at {air_temp_path}")
        df_temp = pd.DataFrame(columns=["timestamp", "temperature"]).set_index(
            "timestamp"
        )
    except Exception as e:
        logger.info(f"Error loading temperature data: {e}")
        df_temp = pd.DataFrame(columns=["timestamp", "temperature"]).set_index(
            "timestamp"
        )

    # --- Humidity Data ---
    try:
        df_humidity = pd.read_csv(humidity_path)
        df_humidity["Date time"] = pd.to_datetime(
            df_humidity["Date time"], format="%Y%m%d%H%M"
        )
        df_humidity = df_humidity.rename(
            columns={
                "Date time": "timestamp",
                "Automatic Weather Station": "station",
                "Relative Humidity(percent)": "humidity",
            }
        )
        if humidity_station:
            df_humidity = df_humidity[df_humidity["station"] == humidity_station]
        df_humidity = df_humidity[["timestamp", "humidity"]].set_index("timestamp")
        # Drop duplicate timestamps to ensure uniqueness
        if df_humidity.index.duplicated().any():
            dup_count = df_humidity.index.duplicated().sum()
            logger.info(
                f"Warning: Humidity data has {dup_count} duplicate timestamps, dropping duplicates."
            )
            df_humidity = df_humidity[~df_humidity.index.duplicated(keep="first")]
    except FileNotFoundError:
        logger.info(f"Warning: Humidity data file not found at {humidity_path}")
        df_humidity = pd.DataFrame(columns=["timestamp", "humidity"]).set_index(
            "timestamp"
        )
    except Exception as e:
        logger.info(f"Error loading humidity data: {e}")
        df_humidity = pd.DataFrame(columns=["timestamp", "humidity"]).set_index(
            "timestamp"
        )

    # --- Insolation Data ---
    try:
        df_insolation = pd.read_csv(insolation_path)
        df_insolation["Date time"] = pd.to_datetime(
            df_insolation["Date time"], format="%Y%m%d%H%M"
        )
        df_insolation = df_insolation.rename(
            columns={
                "Date time": "timestamp",
                "Automatic Weather Station": "station",
                "Global Solar Radiation(watt/square meter)": "global_solar_rad",
                "Direct Solar Radiation(watt/square meter)": "direct_solar_rad",
                "Diffuse Radiation(watt/square meter)": "diffuse_solar_rad",
            }
        )
        if insolation_station:
            df_insolation = df_insolation[
                df_insolation["station"] == insolation_station
            ]
        df_insolation = df_insolation[
            ["timestamp", "global_solar_rad", "direct_solar_rad", "diffuse_solar_rad"]
        ].set_index("timestamp")
        # Drop duplicate timestamps to ensure uniqueness
        if df_insolation.index.duplicated().any():
            dup_count = df_insolation.index.duplicated().sum()
            logger.info(
                f"Warning: Insolation data has {dup_count} duplicate timestamps, dropping duplicates."
            )
            # print some of the duplicate timestamps for debugging
            # logger.info(
            #     f"Duplicate timestamps: {df_insolation.index[df_insolation.index.duplicated()].unique()[:5]}"
            # )
            df_insolation = df_insolation[~df_insolation.index.duplicated(keep="first")]
    except FileNotFoundError:
        logger.error(f"Warning: Insolation data file not found at {insolation_path}")
        df_insolation = pd.DataFrame(
            columns=[
                "timestamp",
                "global_solar_rad",
                "direct_solar_rad",
                "diffuse_solar_rad",
            ]
        ).set_index("timestamp")
    except Exception as e:
        logger.error(f"Error loading insolation data: {e}")
        df_insolation = pd.DataFrame(
            columns=[
                "timestamp",
                "global_solar_rad",
                "direct_solar_rad",
                "diffuse_solar_rad",
            ]
        ).set_index("timestamp")

    # --- Wind Data ---
    try:
        df_wind = pd.read_csv(wind_path)
        df_wind["Date time"] = pd.to_datetime(df_wind["Date time"], format="%Y%m%d%H%M")
        df_wind = df_wind.rename(
            columns={
                "Date time": "timestamp",
                "Automatic Weather Station": "station",
                "10-Minute Mean Wind Direction(Compass points)": "wind_direction",
                "10-Minute Mean Speed(km/hour)": "wind_speed",
            }
        )
        if wind_station:
            df_wind = df_wind[df_wind["station"] == wind_station]
        # wind_Direction screws up the mean, later add it if needed
        df_wind = df_wind[["timestamp", "wind_speed"]].set_index("timestamp")

        df_wind["wind_speed"] = df_wind["wind_speed"].astype(float)

        # Drop duplicate timestamps to ensure uniqueness
        if df_wind.index.duplicated().any():
            dup_count = df_wind.index.duplicated().sum()
            logger.warning(
                f"Warning: Wind data has {dup_count} duplicate timestamps, dropping duplicates."
            )
            df_wind = df_wind[~df_wind.index.duplicated(keep="first")]

        # set wind_direction to categorical type
        # df_wind["wind_direction"] = df_wind["wind_direction"].astype("category")
    except FileNotFoundError:
        logger.warning("Warning: Wind data file not found at wind_consolidated.csv")
        df_wind = pd.DataFrame(
            columns=[
                "timestamp",
                # "wind_direction",
                "wind_speed",
            ]
        ).set_index("timestamp")

    # Align on common timestamps across weather data
    common_idx = (
        df_temp.index.intersection(df_humidity.index)
        .intersection(df_insolation.index)
        .intersection(df_wind.index)
    )
    # Report number of dropped timestamps per dataset
    logger.info(
        f"Original temperature timestamps: {len(df_temp.index)}, dropping {len(df_temp.index.difference(common_idx))} rows"
    )
    logger.info(
        f"Original humidity timestamps: {len(df_humidity.index)}, dropping {len(df_humidity.index.difference(common_idx))} rows"
    )
    logger.info(
        f"Original insolation timestamps: {len(df_insolation.index)}, dropping {len(df_insolation.index.difference(common_idx))} rows"
    )

    # Filter each DataFrame to the common timestamp index
    df_temp = df_temp.loc[common_idx]
    df_humidity = df_humidity.loc[common_idx]
    df_insolation = df_insolation.loc[common_idx]
    df_wind = df_wind.loc[common_idx]

    logger.info(df_temp.head())
    logger.info(df_humidity.head())
    logger.info(df_insolation.head())
    logger.info(df_wind.head())

    # Merge weather data
    df_weather = pd.concat([df_temp, df_humidity, df_insolation, df_wind], axis=1)

    # filter out any rows before 2024-01-01
    df_weather = df_weather[df_weather.index >= "2024-01-01"]

    logger.info(df_weather.dtypes)

    # Resample to hourly, taking the mean
    # For solar radiation, sum might be more appropriate if original data is instantaneous,
    # but mean is used here for consistency with other weather variables as per prompt outline.
    # Max/min could also be considered for temperature.
    df_weather_hourly = df_weather.resample("h").mean()

    # read rainfall/dewpoint data - these are daily, so we will resample them to hourly
    try:
        df_dewpoint = pd.read_csv(DEWPOINT_PATH, header=2)

        # columns are 年/Year,月/Month,日/Day,數值/Value,數據完整性/data Completeness
        # drop na for value
        df_dewpoint["數值/Value"] = pd.to_numeric(
            df_dewpoint["數值/Value"], errors="coerce"
        )
        df_dewpoint = df_dewpoint.dropna(subset=["數值/Value"])
        # make year, month, day int columns
        df_dewpoint["year"] = df_dewpoint["年/Year"].astype(int)
        df_dewpoint["month"] = df_dewpoint["月/Month"].astype(int)
        df_dewpoint["day"] = df_dewpoint["日/Day"].astype(int)
        df_dewpoint["date"] = pd.to_datetime(df_dewpoint[["year", "month", "day"]])

        df_dewpoint = df_dewpoint.rename(
            columns={
                "date": "timestamp",
                "數值/Value": "dewpoint_temp_daily",
            }
        )
        df_dewpoint = df_dewpoint[["timestamp", "dewpoint_temp_daily"]].set_index(
            "timestamp"
        )
        # Resample to hourly, forward fill
        df_dewpoint_hourly = df_dewpoint.resample("h").ffill()
    except FileNotFoundError:
        logger.error(f"Warning: Dewpoint data file not found at {DEWPOINT_PATH}")
        df_dewpoint_hourly = pd.DataFrame(
            columns=["timestamp", "dewpoint_temp_daily"]
        ).set_index("timestamp")

    try:
        df_rainfall = pd.read_csv(RAINFALL_PATH, header=2)

        # drop na for value
        df_rainfall["數值/Value"] = pd.to_numeric(
            df_rainfall["數值/Value"], errors="coerce"
        )
        df_rainfall = df_rainfall.dropna(subset=["數值/Value"])

        df_rainfall["year"] = df_rainfall["年/Year"].astype(int)
        df_rainfall["month"] = df_rainfall["月/Month"].astype(int)
        df_rainfall["day"] = df_rainfall["日/Day"].astype(int)
        df_rainfall["date"] = pd.to_datetime(df_rainfall[["year", "month", "day"]])

        df_rainfall = df_rainfall.rename(
            columns={
                "date": "timestamp",
                "數值/Value": "rainfall_daily",
            }
        )
        df_rainfall = df_rainfall[["timestamp", "rainfall_daily"]].set_index(
            "timestamp"
        )
        # Resample to hourly, forward fill
        df_rainfall_hourly = df_rainfall.resample("h").ffill()
    except FileNotFoundError:
        logger.error(f"Warning: Rainfall data file not found at {RAINFALL_PATH}")
        df_rainfall_hourly = pd.DataFrame(
            columns=["timestamp", "rainfall_daily"]
        ).set_index("timestamp")

    # Merge dewpoint and rainfall data into the main weather DataFrame
    df_weather_hourly = df_weather_hourly.join(df_dewpoint_hourly, how="left")
    df_weather_hourly = df_weather_hourly.join(df_rainfall_hourly, how="left")

    # --- Filter and rename weather columns based on Config.WEATHER_COLUMNS_TO_USE ---
    # from src.config import Config  # Make sure Config is imported

    # Mapping from names in Config.WEATHER_COLUMNS_TO_USE to names in df_weather_hourly
    # config_to_df_name_map = {
    #     "airTemperature": "temperature",
    #     "windSpeed": "wind_speed",
    #     "dewTemperature": "dewpoint_temp_daily",
    #     "relativeHumidity": "humidity",
    #     "globalSolarRadiation": "global_solar_rad",
    #     "directSolarRadiation": "direct_solar_rad",
    #     "diffuseSolarRadiation": "diffuse_solar_rad",
    #     "rainfall": "rainfall_daily",
    # }

    # selected_df_columns = []
    # rename_map = {}

    # for config_name in Config.WEATHER_COLUMNS_TO_USE:
    #     if config_name in config_to_df_name_map:
    #         df_col_name = config_to_df_name_map[config_name]
    #         if df_col_name in df_weather_hourly.columns:
    #             selected_df_columns.append(df_col_name)
    #             if df_col_name != config_name:  # Only rename if different
    #                 rename_map[df_col_name] = config_name
    #         else:
    #             logger.info(
    #                 f"Warning: Weather column '{df_col_name}' (mapped from '{config_name}') not found in Kaggle weather data. Skipping."
    #             )
    #     else:
    #         logger.info(
    #             f"Warning: Weather column name '{config_name}' from Config.WEATHER_COLUMNS_TO_USE has no defined mapping for Kaggle data. Skipping."
    #         )

    # if not selected_df_columns:
    #     logger.info(
    #         "Warning: No weather columns selected based on Config.WEATHER_COLUMNS_TO_USE. Proceeding without weather features from Kaggle dataset."
    #     )
    #     # Return an empty DataFrame with the original index if no weather columns are selected.
    #     # This ensures that the merge operation in preprocess_data_building doesn't fail
    #     # but results in no weather columns being added.
    #     df_weather_hourly = pd.DataFrame(index=df_weather_hourly.index)
    # else:
    #     df_weather_hourly = df_weather_hourly[selected_df_columns]
    #     if rename_map:
    #         df_weather_hourly = df_weather_hourly.rename(columns=rename_map)
    #     logger.info(
    #         f"Filtered Kaggle weather data to use columns: {df_weather_hourly.columns.tolist()} based on Config."
    #     )

    return df_weather_hourly


def load_holiday_data(file_path):
    """Loads and preprocesses holiday data."""
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    # Resample to hourly to match other data, forward fill holiday status
    df_hourly = df.resample("h").ffill()
    return df_hourly[["is_public_holiday"]]


def load_cyclone_data(file_path):
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["datetime"])
    df = df.set_index("date")
    # Resample to hourly to match other data, forward fill cyclone status
    df_hourly = df.resample("h").ffill()
    return df_hourly[["is_cyclone"]]


def merge_data(cooling_df, weather_df, holiday_df, cyclone_df) -> pd.DataFrame:
    """Merges cooling load, weather, and holiday data."""
    merged_df = weather_df.join(cooling_df, how="left")
    merged_df = merged_df.join(holiday_df, how="left")
    merged_df = merged_df.join(cyclone_df, how="left")

    # Fill NA for holiday flag (e.g., if holiday data doesn't cover full range, assume not a holiday)
    merged_df["is_public_holiday"] = (
        merged_df["is_public_holiday"].fillna(0).astype(int)
    )

    # Handle other potential NAs, e.g., from weather data
    # Simple forward fill then backward fill for weather features
    weather_cols = [col for col in weather_df.columns if col in merged_df.columns]
    merged_df[weather_cols] = merged_df[weather_cols].ffill().bfill()

    return merged_df


def preprocess_data_building(
    building_cooling_load_path: str, timegpt_df: pd.DataFrame | None = None
):
    """Main function to load, preprocess, and merge all data for Building A."""
    logger.info(
        f"Loading Building cooling load data from {building_cooling_load_path}..."
    )
    cooling_load = load_building_data(building_cooling_load_path)

    logger.info("Loading weather data...")
    # Using King's Park as the target station, adjust if needed
    weather_data = load_weather_data(
        AIR_TEMP_PATH, HUMIDITY_PATH, INSOLATION_PATH, WIND_PATH
    )

    logger.info(f"Weather data head:\n{weather_data.head()}")

    logger.info("Loading holiday data...")
    holiday_data = load_holiday_data(HOLIDAYS_PATH)

    cyclone_data = load_cyclone_data(CYCLONE_PATH)

    logger.info("Merging data...")
    final_df = merge_data(cooling_load, weather_data, holiday_data, cyclone_data)

    # Ensure data covers 2024 and Jan 2025 for training and potential future use
    # The competition requires prediction for Jan 2025 for Building A.
    # Training data is up to Dec 31, 2024.
    # Weather data should ideally cover up to end of Jan 2025.

    # check if the index is a datetime index
    if not pd.api.types.is_datetime64_any_dtype(final_df.index):
        raise ValueError("The index of the final DataFrame must be a datetime index.")

    # Filter for the relevant period for training (all of 2024)
    # The test period (Jan 2025) will be handled during feature engineering/splitting
    final_df_2024 = final_df[final_df.index.year == 2024]  # type: ignore

    # Also prepare data including Jan 2025 for later prediction if weather data is available
    final_df_with_future_weather: pd.DataFrame = final_df[
        (final_df.index.year == 2024)  # type: ignore
        | ((final_df.index.year == 2025) & (final_df.index.month == 1))  # type: ignore
    ]

    logger.info("Data preprocessing complete.")
    logger.info("Shape of 2024 data:", final_df_2024.shape)
    logger.info("Shape of data including Jan 2025:", final_df_with_future_weather.shape)
    logger.info("\nFirst 5 rows of 2024 data:")
    logger.info(final_df_2024.head())
    logger.info("\nLast 5 rows of 2024 data:")
    logger.info(final_df_2024.tail())

    if timegpt_df is not None and not timegpt_df.empty:
        # merge with final_df_with_future_weather
        logger.info("Merging with TimeGPT data...")
        final_df_with_future_weather = final_df_with_future_weather.merge(
            timegpt_df, how="left", left_index=True, right_index=True
        )

    # prepare data df by dropping rows with NaN in target column
    final_df_with_data = final_df_with_future_weather.dropna(subset=[Config.TARGET_COL])

    # The function should return the dataframe that includes weather for the prediction period
    # if available, as feature engineering might need it for lags.
    return final_df_with_future_weather, final_df_with_data


def load_timegpt_data(csv_file: str):
    """Loads TimeGPT data from a CSV file."""
    try:
        df = pd.read_csv(csv_file)
        df["record_timestamp"] = pd.to_datetime(df["record_timestamp"])
        df = df.set_index("record_timestamp")
        return df
    except FileNotFoundError:
        logger.error(f"TimeGPT data file not found at {csv_file}")
        return None
    except Exception as e:
        logger.error(f"Error loading TimeGPT data: {e}")
        return None


if __name__ == "__main__":
    # This is for testing the script directly
    # Ensure your CWD is the project root when running this directly,
    # or adjust file paths.
    # Example: python src/xgboost/data_preprocessing.py

    # Adjust paths if running from a different directory than project root
    import os

    # If running from hk-building-kaggle-challenge/src/xgboost
    if os.getcwd().endswith("src\\xgboost") or os.getcwd().endswith("src/xgboost"):
        PROJECT_ROOT = "../.."
    # If running from hk-building-kaggle-challenge/src
    elif os.getcwd().endswith("src"):
        PROJECT_ROOT = ".."
    # If running from hk-building-kaggle-challenge (project root)
    else:
        PROJECT_ROOT = "."

    BUILDING_B_COOLING_LOAD_PATH = f"{PROJECT_ROOT}/{BUILDING_B_COOLING_LOAD_PATH}"
    HOLIDAYS_PATH = f"{PROJECT_ROOT}/{HOLIDAYS_PATH}"
    AIR_TEMP_PATH = f"{PROJECT_ROOT}/{AIR_TEMP_PATH}"
    HUMIDITY_PATH = f"{PROJECT_ROOT}/{HUMIDITY_PATH}"
    INSOLATION_PATH = f"{PROJECT_ROOT}/{INSOLATION_PATH}"

    # processed_data = preprocess_data_building(BUILDING_B_COOLING_LOAD_PATH)
    # logger.info("\nFirst 5 rows of processed data (including Jan 2025 weather if available):")
    # logger.info(processed_data.head())
    # logger.info("\nLast 5 rows of processed data (including Jan 2025 weather if available):")
    # logger.info(processed_data.tail())
    # logger.info(f"\nProcessed data shape: {processed_data.shape}")
    # logger.info(f"\nProcessed data columns: {processed_data.columns.tolist()}")
    # logger.info(f"\nProcessed data info: {processed_data.info()}")

    # # Check for NaNs
    # logger.info("\nNaN counts in processed data:")
    # logger.info(processed_data.isnull().sum())
