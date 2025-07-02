import pandas as pd
import logging
from src.config import Config
from pathlib import Path

logger = logging.getLogger(__name__)


def load_all_building_dfs() -> dict[str, pd.DataFrame]:
    """
    Load all building dataframes from the specified directory.

    Returns:
        dict[str, pd.DataFrame]: A dictionary where keys are building IDs and values are their respective dataframes.
    """
    weather_data = load_all_weather_data()

    holiday_data = load_holiday_data(Config.HOLIDAY_DATA_PATH)

    cyclone_data = load_cyclone_data(Config.CYCLONE_DATA_PATH)

    building_dfs = {}
    for building_id in Config.BUILDING_IDS:
        file_path = (
            Config.BUILDING_DATA_DIR / f"Building_{building_id}_summary_table.csv"
        )
        try:
            building_df = load_building_df(file_path, building_id)

            # merge with exogenous data (join to weather data, because weather data has longer time range)
            df = weather_data.join(building_df, how="left")
            df = df.join(holiday_data, how="left")
            df = df.join(cyclone_data, how="left")

            # filter out rows according to range
            if building_id in ["A", "B"]:
                df = df.loc[Config.AB_FILTER[0] : Config.AB_FILTER[1]]
                
            elif building_id in ["C", "D"]:
                df = df.loc[Config.CD_FILTER[0] : Config.CD_FILTER[1]]
            else:
                logger.warning(
                    f"Building ID {building_id} not recognized for filtering. No filter applied."
                )

            df[Config.BUILDING_ID_COL] = building_id
            df[Config.BUILDING_ID_COL] = df[Config.BUILDING_ID_COL].astype("category")

            building_dfs[building_id] = df
            logger.info(f"Loaded data for building {building_id} from {file_path}")
        except FileNotFoundError:
            logger.error(f"File not found for building {building_id}: {file_path}")
        except Exception as e:
            logger.error(f"Error loading data for building {building_id}: {e}")

    return building_dfs


def load_building_df(filepath: Path, building_id: str) -> pd.DataFrame:
    """
    Load a single building dataframe from the specified file path.

    Args:
        filepath (str): The path to the CSV file containing the building data.

    Returns:
        pd.DataFrame: The loaded dataframe.
    """
    try:
        df = pd.read_csv(filepath)

        # process the dataframe
        df[Config.TIMESTAMP_COL] = pd.to_datetime(
            df["record_timestamp"], format="%d/%m/%Y %H:%M"
        )

        # set the timestamp column as index
        df = df.set_index(Config.TIMESTAMP_COL)

        cooling_load_cols = [col for col in df.columns if "cooling_load" in col]
        df[Config.TARGET_COL] = df[cooling_load_cols].sum(axis=1)

        # resample to hourly frequency
        df = df.resample("h").agg({Config.TARGET_COL: "mean"})

        # interpolate missing values (limit of 3)
        df[Config.TARGET_COL] = df[Config.TARGET_COL].interpolate(
            method="linear", limit=3, limit_direction="both"
        )

        # final dataframe with required columns
        df = df[[Config.TARGET_COL]].copy()

        logger.info(f"Loaded data from {filepath}")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {filepath}")
        return pd.DataFrame()  # Return an empty DataFrame if file not found
    except Exception as e:
        logger.error(f"Error loading data from {filepath}: {e}")
        return pd.DataFrame()  # Return an empty DataFrame on error


def load_weather_data_hourly(
    filepath: Path,
    column_mapping: dict[str, str],
    time_column: str = "Date time",
    station_column: str = "Automatic Weather Station",
    target_station: str = "Sha Tin",
) -> pd.DataFrame:
    try:
        df = pd.read_csv(filepath)
        df[time_column] = pd.to_datetime(df[time_column], format="%Y%m%d%H%M")

        # set the time column as index
        df = df.set_index(time_column)

        # drop rows before 2024
        df = df[df.index >= pd.Timestamp("2024-01-01")]

        # extract the rows with the target station
        df = df[df[station_column] == target_station]

        # only keep the relevant columns
        df = df[list(column_mapping.keys())]

        # convert columns to numeric, coercing errors to NaN
        for col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        # rename columns based on the provided mapping
        df = df.rename(columns=column_mapping)

        # check for duplicate timestamps
        if df.index.duplicated().any():
            dup_count = df.index.duplicated().sum()
            logger.warning(
                f"Warning: Weather data has {dup_count} duplicate timestamps, dropping duplicates."
            )
            df = df[~df.index.duplicated(keep="first")]

        # resample to hourly frequency
        df = df.resample("h").mean()

        return df
    except FileNotFoundError:
        logger.error(f"Warning: Data file not found at {filepath}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Error loading weather data from {filepath}: {e}", exc_info=True)
        return pd.DataFrame()


def load_weather_data_daily(
    filepath: Path, column_mapping: dict[str, str]
) -> pd.DataFrame:
    try:
        df = pd.read_csv(filepath, header=2)

        # check if the required columns are present
        required_columns = ["年/Year", "月/Month", "日/Day", "數值/Value"]
        if not all(col in df.columns for col in required_columns):
            logger.error(
                f"Error: Required columns {required_columns} not found in {filepath}"
            )
            return pd.DataFrame()

        # convert value columns to numeric, coercing errors to NaN
        df["數值/Value"] = pd.to_numeric(df["數值/Value"], errors="coerce")

        # fill missing values by interpolating
        df["數值/Value"] = df["數值/Value"].interpolate(method="linear", limit=2)

        # check how many NaN values are left
        if df["數值/Value"].isna().sum() > 0:
            logger.warning(
                f"Warning: There are still {df['數值/Value'].isna().sum()} NaN values in {filepath} after interpolation."
            )

        df = df.dropna(subset=["數值/Value"])

        df["year"] = pd.to_numeric(
            df["年/Year"], errors="coerce", downcast="integer"
        ).dropna()
        df["month"] = pd.to_numeric(
            df["月/Month"], errors="coerce", downcast="integer"
        ).dropna()
        df["day"] = pd.to_numeric(
            df["日/Day"], errors="coerce", downcast="integer"
        ).dropna()
        df.loc[:, Config.TIMESTAMP_COL] = pd.to_datetime(df[["year", "month", "day"]])
        df = df.set_index(Config.TIMESTAMP_COL)

        # remove any rows before 2024 (these datasets go very far back)
        df = df[df.index >= pd.Timestamp("2024-01-01")]

        # keep only the relevant columns
        df = df[list(column_mapping.keys())]

        df = df.rename(columns=column_mapping)

        # Resample to hourly

        df_hourly = df.resample("h").ffill()

        return df_hourly

    except FileNotFoundError:
        logger.error(f"Warning: Rainfall data file not found at {filepath}")
        return pd.DataFrame()


def load_temp_data() -> pd.DataFrame:
    """Load temperature data from the specified path."""
    air_temp_path = Config.AIR_TEMPERATURE_DATA_PATH
    column_mapping = {
        "Air Temperature(degree Celsius)": "temperature",
    }
    df = load_weather_data_hourly(
        air_temp_path, column_mapping, target_station="Sha Tin"
    )
    return df


def load_humidity_data() -> pd.DataFrame:
    """Load humidity data from the specified path."""
    humidity_path = Config.HUMIDITY_DATA_PATH
    column_mapping = {
        "Relative Humidity(percent)": "humidity",
    }
    df = load_weather_data_hourly(
        humidity_path, column_mapping, target_station="Sha Tin"
    )
    return df


def load_insolation_data() -> pd.DataFrame:
    """Load insolation data from the specified path."""
    insolation_path = Config.INSOLATION_DATA_PATH
    column_mapping = {
        "Global Solar Radiation(watt/square meter)": "global_solar_rad",
        "Direct Solar Radiation(watt/square meter)": "direct_solar_rad",
        "Diffuse Radiation(watt/square meter)": "diffuse_solar_rad",
    }
    df = load_weather_data_hourly(
        insolation_path, column_mapping, target_station="King's Park"
    )
    return df


def load_wind_data() -> pd.DataFrame:
    """Load wind data from the specified path."""
    wind_path = Config.WIND_DATA_PATH
    column_mapping = {
        "10-Minute Mean Speed(km/hour)": "wind_speed",
    }
    df = load_weather_data_hourly(wind_path, column_mapping, target_station="Sha Tin")
    return df


def load_rainfall_data() -> pd.DataFrame:
    """Load rainfall data from the specified path."""
    rainfall_path = Config.RAINFALL_DATA_PATH
    column_mapping = {
        "數值/Value": "rainfall_daily",
    }
    df = load_weather_data_daily(rainfall_path, column_mapping)
    return df


def load_dewpoint_data() -> pd.DataFrame:
    """Load dewpoint data from the specified path."""
    dewpoint_path = Config.DEWPOINT_DATA_PATH
    column_mapping = {
        "數值/Value": "dewpoint_temp_daily",
    }
    df = load_weather_data_daily(dewpoint_path, column_mapping)
    return df


def load_all_weather_data() -> pd.DataFrame:
    """Load all weather data and merge into a single DataFrame."""
    temp_df = load_temp_data()
    humidity_df = load_humidity_data()
    insolation_df = load_insolation_data()
    wind_df = load_wind_data()
    rainfall_df = load_rainfall_data()
    dewpoint_df = load_dewpoint_data()

    # Merge all weather data on the index (timestamp)
    weather_data = (
        temp_df.join(humidity_df)
        .join(insolation_df)
        .join(wind_df)
        .join(rainfall_df)
        .join(dewpoint_df)
    )

    # interpolate missing values in the weather data
    weather_data = weather_data.interpolate(method="linear", limit=1, limit_direction="both")

    return weather_data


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
    df_hourly["is_cyclone"] = df_hourly["is_cyclone"].astype(bool).astype("category")
    return df_hourly[["is_cyclone"]]

def load_timegpt_series(building_id: str) -> pd.Series:
    """
    Load the TimeGPT series from the specified path.

    Returns:
        pd.Series: The TimeGPT series with timestamps as index.
    """
    timegpt_path = Config.TIMEGPT_DATA_DIR / f"timegpt_features_building_{building_id}.csv"
    df = pd.read_csv(timegpt_path, parse_dates=["record_timestamp"], index_col="record_timestamp")
    return df["timegpt_prediction"]

def load_timegpt_series_all_buildings() -> dict[str, pd.Series]:
    """
    Load TimeGPT series for all buildings.

    Returns:
        dict[str, pd.Series]: A dictionary where keys are building IDs and values are their respective TimeGPT series.
    """
    timegpt_series = {}
    for building_id in Config.BUILDING_IDS:
        timegpt_series[building_id] = load_timegpt_series(building_id)
    return timegpt_series
