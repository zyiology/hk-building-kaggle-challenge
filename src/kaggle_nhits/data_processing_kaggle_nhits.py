import pandas as pd
import logging
from src.config import Config

logger = logging.getLogger(__name__)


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


def load_building_data(file_path: str) -> pd.DataFrame:
    """
    Loads and preprocesses cooling load data for a single building.
    - Reads CSV from file_path.
    - Converts 'record_timestamp' to 'ds' (datetime).
    - Sums 'cooling_load' columns into 'y'.
    - Resamples to hourly data, taking the mean of 'y'.
    - Fills any gaps in the hourly index with NaNs.

    Args:
        file_path (str): Path to the building's cooling load CSV file.

    Returns:
        pd.DataFrame: Processed DataFrame with 'ds' as DatetimeIndex and 'y' as column.
    """
    df = pd.read_csv(file_path)
    df["ds"] = pd.to_datetime(
        df["record_timestamp"], format="%d/%m/%Y %H:%M"
    )  # Renamed to ds

    # Select cooling load columns and sum them
    cooling_load_cols = [col for col in df.columns if "cooling_load" in col]
    df["y"] = df[cooling_load_cols].sum(axis=1)  # Renamed to y

    df = df[["ds", "y"]]  # Use new names
    df = df.set_index("ds")  # Set ds as index for resampling

    # Resample to hourly, taking the mean
    df_hourly = df.resample("h").agg({"y": "mean"}).dropna()

    # ensure there are no missing timestamps between the start and end of the data
    full_range = pd.date_range(
        start=df_hourly.index.min(), end=df_hourly.index.max(), freq="h"
    )
    missing_timestamps = full_range.difference(df_hourly.index)
    if not missing_timestamps.empty:
        logger.warning(
            f"Warning: Missing timestamps in cooling load data for {file_path}: {missing_timestamps}"
        )
        # Reindex to fill missing timestamps with NaN
        df_hourly = df_hourly.reindex(full_range)

    return df_hourly  # ds is still index here


def load_weather_data(
    air_temp_path,
    humidity_path,
    insolation_path,
    wind_path,
    temp_station="Sha Tin",
    humidity_station="Sha Tin",
    insolation_station="King's Park",
    wind_station="Sha Tin",
) -> pd.DataFrame:
    """
    Loads, preprocesses, and merges various weather data sources for specified stations.
    - Temperature, humidity, insolation, wind data are loaded from CSVs, filtered by station,
      and merged on common timestamps.
    - Daily dewpoint and rainfall data are loaded, resampled to hourly, and then joined.
    - All data is resampled to hourly means (except dewpoint/rainfall which are ffilled).
    - The resulting DataFrame has a DatetimeIndex.

    Args:
        air_temp_path (str): Path to air temperature CSV.
        humidity_path (str): Path to humidity CSV.
        insolation_path (str): Path to insolation CSV.
        wind_path (str): Path to wind CSV.
        temp_station (str): Name of the temperature station to filter by.
        humidity_station (str): Name of the humidity station to filter by.
        insolation_station (str): Name of the insolation station to filter by.
        wind_station (str): Name of the wind station to filter by.

    Returns:
        pd.DataFrame: Processed weather DataFrame with DatetimeIndex and hourly weather features.
    """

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

    return df_weather_hourly


def load_holiday_data(file_path):
    """Loads and preprocesses holiday data."""
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    # Resample to hourly to match other data, forward fill holiday status
    df_hourly = df.resample("h").ffill()
    return df_hourly[["is_public_holiday"]]


def load_cyclone_data(file_path: str) -> pd.DataFrame:
    """
    Loads and preprocesses cyclone data.
    - Reads CSV from file_path.
    - Converts 'datetime' to 'date' (datetime object).
    - Sets 'date' as index.
    - Resamples to hourly, forward filling the 'is_cyclone' status.

    Args:
        file_path (str): Path to the cyclone data CSV.

    Returns:
        pd.DataFrame: Processed DataFrame with 'date' as DatetimeIndex and 'is_cyclone' column.
    """
    df = pd.read_csv(file_path)
    df["date"] = pd.to_datetime(df["datetime"])
    df = df.set_index("date")
    # Resample to hourly to match other data, forward fill cyclone status
    df_hourly = df.resample("h").ffill()
    return df_hourly[["is_cyclone"]]


def merge_data(
    cooling_df: pd.DataFrame,
    weather_df: pd.DataFrame,
    holiday_df: pd.DataFrame,
    cyclone_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merges cooling load, weather, holiday, and cyclone data.
    - Weather data is used as the base for the join (left join for others).
    - 'is_public_holiday' and 'is_cyclone' are filled with 0 for NaNs.
    - Specified weather columns are forward-filled then backward-filled to handle missing values.

    Args:
        cooling_df (pd.DataFrame): DataFrame with cooling load data ('y'), indexed by 'ds'.
        weather_df (pd.DataFrame): DataFrame with weather features, indexed by 'ds'.
        holiday_df (pd.DataFrame): DataFrame with holiday flag, indexed by 'ds'.
        cyclone_df (pd.DataFrame): DataFrame with cyclone flag, indexed by 'ds'.

    Returns:
        pd.DataFrame: Merged DataFrame, indexed by 'ds'.
    """
    # use weather_df as base since I want to know future weather for prediction
    merged_df = weather_df.join(cooling_df, how="left")
    merged_df = merged_df.join(holiday_df, how="left")
    merged_df = merged_df.join(cyclone_df, how="left")

    # Fill NA for holiday and cyclone flags
    merged_df["is_public_holiday"] = (
        merged_df["is_public_holiday"].fillna(0).astype(int)
    )
    merged_df["is_cyclone"] = merged_df["is_cyclone"].fillna(0).astype(int)

    # Handle other potential NAs, e.g., from weather data
    # Simple forward fill then backward fill for weather features
    # These column names are the ones *before* mapping to Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS
    weather_cols_to_fill = [
        "temperature",
        "humidity",
        "global_solar_rad",
        "direct_solar_rad",
        "diffuse_solar_rad",
        "wind_speed",
        "dewpoint_temp_daily",
        "rainfall_daily",
    ]
    # Ensure only existing columns are selected for ffill/bfill
    existing_weather_cols_to_fill = [
        col for col in weather_cols_to_fill if col in merged_df.columns
    ]
    merged_df[existing_weather_cols_to_fill] = (
        merged_df[existing_weather_cols_to_fill].ffill().bfill()
    )

    return merged_df  # ds is still index here


def preprocess_data_building(
    building_id_key: str, building_cooling_load_path: str
) -> pd.DataFrame:
    """
    Main processing pipeline for a single building's data for NHiTS.
    - Loads cooling, weather, holiday, and cyclone data.
    - Merges them.
    - Filters data from 2024 onwards.
    - Resets 'ds' from index to a column.
    - Adds 'unique_id' column (using building_id_key).
    - Ensures all weather columns expected by NHiTS (from Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS) are present,
      filling missing ones with 0.
    - Selects and reorders columns to: unique_id, ds, y, and weather features.
    - Drops rows where 'y' is NaN.

    Args:
        building_id_key (str): Identifier for the building (e.g., "A", "B"). Used as unique_id.
        building_cooling_load_path (str): Path to the building's cooling load CSV.

    Returns:
        pd.DataFrame: Fully processed DataFrame for the building, ready for NHiTS.
    """
    logger.info(
        f"Loading Building {building_id_key} cooling load data from {building_cooling_load_path}..."
    )
    # cooling_load has 'ds' as index and 'y' as column
    cooling_load_df = load_building_data(building_cooling_load_path)

    logger.info("Loading weather data...")
    # weather_data has 'ds' (timestamp) as index and weather columns
    weather_data_df = load_weather_data(
        AIR_TEMP_PATH, HUMIDITY_PATH, INSOLATION_PATH, WIND_PATH
    )

    logger.info("Loading holiday data...")
    holiday_data_df = load_holiday_data(HOLIDAYS_PATH)  # 'ds' (date) as index

    logger.info("Loading cyclone data...")
    cyclone_data_df = load_cyclone_data(CYCLONE_PATH)  # 'ds' (date) as index

    logger.info(f"Merging data for Building {building_id_key}...")
    # final_df will have 'ds' as index
    final_df = merge_data(
        cooling_load_df, weather_data_df, holiday_data_df, cyclone_data_df
    )

    if not isinstance(final_df.index, pd.DatetimeIndex):
        raise ValueError(
            f"Final DataFrame for Building {building_id_key} does not have a DatetimeIndex."
        )

    if final_df.index.name == "timestamp":
        # If the index is named 'timestamp', rename it to 'ds' for consistency
        final_df.index.name = "ds"

    # Filter data for relevant period (e.g., 2024 and Jan 2025 for prediction)
    # This might need adjustment based on actual data availability and training needs
    # For now, let's keep all data from 2024 onwards
    final_df = final_df[final_df.index.year >= 2024]

    # Add unique_id column
    final_df["unique_id"] = building_id_key

    # Ensure all required weather columns by NHiTS are present, fill with 0 if not (e.g. if a weather file was missing)
    for col in Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS:
        if col not in final_df.columns:
            logger.warning(
                f"Weather column {col} not found after merge for building {building_id_key}. Filling with 0."
            )
            final_df[col] = 0

    # Select and reorder columns for NHiTS: unique_id, ds, y, and then weather columns
    ordered_columns = ["unique_id", "y"] + Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS
    # Filter out any columns that might not exist if data loading failed for some parts (though handled by filling with 0 above)
    final_df = final_df[[col for col in ordered_columns if col in final_df.columns]]

    # Drop rows where 'y' is NaN, as these cannot be used for training/evaluation
    # final_df.dropna(subset=["y"], inplace=True)

    return final_df


def load_all_buildings_for_nhits() -> pd.DataFrame | None:
    """
    Loads, preprocesses, and combines data for all Kaggle buildings specified in Config
    for use with the NHiTS model.

    Iterates through `Config.KAGGLE_BUILDING_COOLING_LOAD_PATH`, calling
    `preprocess_data_building` for each. The resulting DataFrames are concatenated.

    Returns:
        pd.DataFrame | None: A single DataFrame containing processed data for all
                              buildings, or None if no data could be processed.
                              The DataFrame has columns: 'unique_id', 'ds', 'y',
                              and future exogenous features defined in
                              `Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS`.
    """
    all_building_dfs = []
    for building_key, path in Config.KAGGLE_BUILDING_COOLING_LOAD_PATH.items():
        logger.info(f"Processing Building {building_key} for NHiTS...")
        try:
            # Pass the building key (e.g., "A", "B") to be used as unique_id
            building_df = preprocess_data_building(building_key, path)
            if not building_df.empty:
                all_building_dfs.append(building_df)
            else:
                logger.warning(
                    f"No data returned for Building {building_key} after preprocessing."
                )
        except FileNotFoundError as e:
            logger.error(
                f"Cooling load data file for Building {building_key} not found at {path}: {e}"
            )
            continue
        except Exception as e:
            logger.error(
                f"Error processing Building {building_key} data: {e}",
                exc_info=True,
            )
            continue

    if not all_building_dfs:
        logger.warning("No building data available after processing all buildings.")
        return None

    combined_df = pd.concat(all_building_dfs)
    logger.info(
        f"Combined data for NHiTS. Shape: {combined_df.shape}, Columns: {combined_df.columns.tolist()}"
    )
    return combined_df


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
