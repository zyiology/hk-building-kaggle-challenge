import pandas as pd
import numpy as np
from typing import List, Tuple

# Assuming these paths are relative to the project root
# Will be adapted from src/xgboost/data_preprocessing.py
BUILDING_A_DATA = "data/cooling_load_calculated/Building_A_summary_table.csv"
BUILDING_B_DATA = "data/cooling_load_calculated/Building_B_summary_table.csv"
BUILDING_C_DATA = "data/cooling_load_calculated/Building_C_summary_table.csv"
BUILDING_D_DATA = "data/cooling_load_calculated/Building_D_summary_table.csv"
HOLIDAYS_PATH = "data/public_holidays_calendar.csv"
AIR_TEMP_PATH = "data/hk_weather/air_temp_consolidated.csv"
HUMIDITY_PATH = "data/hk_weather/humidity_consolidated.csv"
INSOLATION_PATH = "data/hk_weather/insolation_consolidated.csv"

TARGET_COL = "total_cooling_load"


# --- Copied and adapted from src/xgboost/data_preprocessing.py ---
def load_building_data(file_path: str) -> pd.DataFrame:
    """Loads and preprocesses cooling load data for a given Building."""
    try:
        df = pd.read_csv(file_path)
        df["record_timestamp"] = pd.to_datetime(
            df["record_timestamp"], format="%d/%m/%Y %H:%M"
        )
        cooling_load_cols = [col for col in df.columns if "cooling_load" in col]
        df[TARGET_COL] = df[cooling_load_cols].sum(axis=1)
        df = df[["record_timestamp", TARGET_COL]]
        df = df.set_index("record_timestamp")
        df_hourly = (
            df.resample("h").agg({TARGET_COL: "mean"}).dropna(subset=[TARGET_COL])
        )
        return df_hourly
    except FileNotFoundError:
        print(f"Warning: Building data file not found at {file_path}")
        # Return empty DataFrame with correct columns if file not found
        return pd.DataFrame(columns=[TARGET_COL]).set_index(pd.DatetimeIndex([]))
    except Exception as e:
        print(f"Error loading building data from {file_path}: {e}")
        return pd.DataFrame(columns=[TARGET_COL]).set_index(pd.DatetimeIndex([]))


def load_weather_data(
    air_temp_path: str,
    humidity_path: str,
    insolation_path: str,
    temp_station: str = "Sha Tin",
    humidity_station: str = "Sha Tin",
    insolation_station: str = "King's Park",
) -> pd.DataFrame:
    """Loads, preprocesses, and merges weather data from specified station."""
    dfs_weather = []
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
        df_temp = df_temp[~df_temp.index.duplicated(keep="first")]
        dfs_weather.append(df_temp)
    except FileNotFoundError:
        print(f"Warning: Temperature data file not found at {air_temp_path}")
    except Exception as e:
        print(f"Error loading temperature data: {e}")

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
        df_humidity = df_humidity[~df_humidity.index.duplicated(keep="first")]
        dfs_weather.append(df_humidity)
    except FileNotFoundError:
        print(f"Warning: Humidity data file not found at {humidity_path}")
    except Exception as e:
        print(f"Error loading humidity data: {e}")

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
        df_insolation = df_insolation[~df_insolation.index.duplicated(keep="first")]
        dfs_weather.append(df_insolation)
    except FileNotFoundError:
        print(f"Warning: Insolation data file not found at {insolation_path}")
    except Exception as e:
        print(f"Error loading insolation data: {e}")

    if not dfs_weather:
        # Return empty DataFrame with expected columns if no weather data could be loaded
        return pd.DataFrame(
            columns=[
                "temperature",
                "humidity",
                "global_solar_rad",
                "direct_solar_rad",
                "diffuse_solar_rad",
            ]
        ).set_index(pd.DatetimeIndex([]))

    df_weather_merged = pd.concat(dfs_weather, axis=1)

    # Ensure all expected weather columns exist, fill with NaN if not
    expected_weather_cols = [
        "temperature",
        "humidity",
        "global_solar_rad",
        "direct_solar_rad",
        "diffuse_solar_rad",
    ]
    for col in expected_weather_cols:
        if col not in df_weather_merged.columns:
            df_weather_merged[col] = np.nan

    df_weather_hourly = df_weather_merged.resample("H").mean()
    return df_weather_hourly


def load_holiday_data(file_path: str) -> pd.DataFrame:
    """Loads and preprocesses holiday data."""
    try:
        df = pd.read_csv(file_path)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
        df_hourly = df.resample("H").ffill()
        return df_hourly[["is_public_holiday"]]
    except FileNotFoundError:
        print(f"Warning: Holiday data file not found at {file_path}")
        return pd.DataFrame(columns=["is_public_holiday"]).set_index(
            pd.DatetimeIndex([])
        )
    except Exception as e:
        print(f"Error loading holiday data from {file_path}: {e}")
        return pd.DataFrame(columns=["is_public_holiday"]).set_index(
            pd.DatetimeIndex([])
        )


def merge_data(
    cooling_df: pd.DataFrame, weather_df: pd.DataFrame, holiday_df: pd.DataFrame
) -> pd.DataFrame:
    """Merges cooling load, weather, and holiday data."""
    # Start with weather data as the base for the full time range
    merged_df = weather_df.copy()

    # Join cooling load data
    if not cooling_df.empty:
        merged_df = merged_df.join(cooling_df, how="left")
    else:  # Ensure TARGET_COL exists even if cooling_df is empty
        merged_df[TARGET_COL] = np.nan

    # Join holiday data
    if not holiday_df.empty:
        merged_df = merged_df.join(holiday_df, how="left")
        merged_df["is_public_holiday"] = (
            merged_df["is_public_holiday"].fillna(0).astype(int)
        )
    else:  # Ensure is_public_holiday exists
        merged_df["is_public_holiday"] = 0

    # Forward fill then backward fill weather features and holiday features
    # to handle missing values after join operations or from resampling
    weather_cols_in_merged = [
        col for col in weather_df.columns if col in merged_df.columns
    ]
    if weather_cols_in_merged:
        merged_df[weather_cols_in_merged] = (
            merged_df[weather_cols_in_merged].ffill().bfill()
        )

    if (
        "is_public_holiday" in merged_df.columns
    ):  # Should always be true due to above handling
        merged_df["is_public_holiday"] = (
            merged_df["is_public_holiday"].ffill().bfill().astype(int)
        )

    return merged_df


# --- N-BEATSx specific data preparation ---


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates time-based features known in the future."""
    df_time = df.copy()
    # df_time["hour_of_day"] = df_time.index.hour
    # df_time["day_of_week"] = df_time.index.dayofweek  # Monday=0, Sunday=6
    # df_time["month"] = df_time.index.month
    # df_time["day_of_year"] = df_time.index.dayofyear
    # # is_weekend: 0 for weekday, 1 for weekend
    # df_time["is_weekend"] = df_time["day_of_week"].isin([5, 6]).astype(int)

    # # Cyclical features
    # df_time["hour_sin"] = np.sin(2 * np.pi * df_time["hour_of_day"] / 24)
    # df_time["hour_cos"] = np.cos(2 * np.pi * df_time["hour_of_day"] / 24)
    # df_time["month_sin"] = np.sin(2 * np.pi * df_time["month"] / 12)
    # df_time["month_cos"] = np.cos(2 * np.pi * df_time["month"] / 12)

    # # Occupancy-related feature (assumes standard office hours)
    is_weekday = ~df_time.index.dayofweek.isin([5, 6])
    is_workhour = (df_time.index.hour >= 8) & (df_time.index.hour <= 17)
    # # is_not_holiday needs to be handled carefully if 'is_public_holiday' comes from external source
    # # For now, let's base it on df_time's 'is_public_holiday' if present
    # is_not_holiday = 1  # Default to not a holiday
    if "is_public_holiday" in df_time.columns:
        is_not_holiday = df_time["is_public_holiday"] == 0
    else:
        raise ValueError(
            "Column 'is_public_holiday' not found in DataFrame. Ensure holiday data is loaded."
        )
    df_time["is_working_hour"] = (is_weekday & is_workhour & is_not_holiday).astype(int)

    return df_time


def prepare_nbeatsx_data(
    building_ids: List[str] = ["A", "B", "C", "D"],
    min_date: str = "2024-01-01 00:00:00",  # Competition data starts earlier, but for consistency
    max_date: str = "2025-01-31 23:00:00",  # Ensure weather/calendar data covers this for future predictions
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str], List[str], List[str]]:
    """
    Prepares data for N-BEATSx model.
    Loads data for specified buildings, merges with weather and holidays,
    creates time features, and formats for NeuralForecast.
    """
    all_buildings_df_list = []

    building_data_paths = {
        "A": BUILDING_A_DATA,
        "B": BUILDING_B_DATA,
        "C": BUILDING_C_DATA,
        "D": BUILDING_D_DATA,
    }

    # Load common weather and holiday data once
    # Ensure date range for weather/holidays covers training and forecast horizon
    full_date_range_index = pd.date_range(
        start=min_date, end=max_date, freq="h", name="ds"
    )

    weather_df_full_range = load_weather_data(
        AIR_TEMP_PATH, HUMIDITY_PATH, INSOLATION_PATH
    )
    if weather_df_full_range.empty:
        # Create an empty df with full range if weather loading failed but columns are known
        weather_df_full_range = pd.DataFrame(
            index=full_date_range_index,
            columns=[
                "temperature",
                "humidity",
                "global_solar_rad",
                "direct_solar_rad",
                "diffuse_solar_rad",
            ],
        )
    else:
        weather_df_full_range = weather_df_full_range.reindex(full_date_range_index)

    holiday_df_full_range = load_holiday_data(HOLIDAYS_PATH)
    if holiday_df_full_range.empty:
        holiday_df_full_range = pd.DataFrame(
            index=full_date_range_index, columns=["is_public_holiday"]
        )
        holiday_df_full_range["is_public_holiday"] = (
            0  # Assume no holidays if file not found
        )
    else:
        holiday_df_full_range = holiday_df_full_range.reindex(full_date_range_index)
        holiday_df_full_range["is_public_holiday"] = holiday_df_full_range[
            "is_public_holiday"
        ].fillna(0)

    for building_id in building_ids:
        print(f"Processing data for Building {building_id}...")
        building_cooling_df = load_building_data(building_data_paths[building_id])

        # Merge this specific building's data with the common full-range weather/holiday data
        # The `merge_data` function will align on the weather_df's index (which is full_date_range_index)
        # and left-join cooling load.
        df_merged_building = merge_data(
            building_cooling_df,
            weather_df_full_range.copy(),
            holiday_df_full_range.copy(),
        )

        df_merged_building.index.name = "ds"  # NeuralForecast expects 'ds'
        df_merged_building = df_merged_building.reset_index()
        df_merged_building["unique_id"] = building_id

        # Rename target column to 'y'
        df_merged_building = df_merged_building.rename(columns={TARGET_COL: "y"})

        all_buildings_df_list.append(df_merged_building)

    if not all_buildings_df_list:
        # Return empty structures if no data could be processed
        return pd.DataFrame(), pd.DataFrame(), [], [], []

    final_df = pd.concat(all_buildings_df_list, ignore_index=True)

    # Create time features on the combined dataframe
    # Set 'ds' as index for create_time_features, then reset
    final_df = final_df.set_index("ds")
    final_df = create_time_features(final_df)
    final_df = final_df.reset_index()

    # Define feature lists
    # Weather columns are known future exogenous if forecasts are used
    weather_cols = [
        "temperature",
        "humidity",
        "global_solar_rad",
        "direct_solar_rad",
        "diffuse_solar_rad",
    ]
    # Time features are known future exogenous
    time_cols = [
        # "hour_of_day",
        # "day_of_week",
        # "month",
        # "day_of_year",
        # "is_weekend",
        # "hour_sin",
        # "hour_cos",
        # "month_sin",
        # "month_cos",
        "is_working_hour",
    ]
    # Holiday feature is known future exogenous
    holiday_cols = ["is_public_holiday"]

    futr_exog_list = weather_cols + time_cols + holiday_cols
    hist_exog_list: List[
        str
    ] = []  # No purely historical exogenous features identified for now
    stat_exog_list: List[str] = [
        "unique_id_cat"
    ]  # For building ID as a static categorical

    # Ensure all exogenous columns exist, fill with 0 or appropriate default if missing
    for col in futr_exog_list:
        if col not in final_df.columns:
            final_df[col] = 0  # Or np.nan then fill, depending on expected behavior
            print(
                f"Warning: Future exogenous column {col} not found. Added with default value 0."
            )

    # Prepare static features DataFrame
    # 'unique_id' is already present, we might need to convert it to categorical for NBEATSx
    # if it handles static categoricals directly, or create dummies.
    # For now, let's assume NBEATSx can use a numerical representation or we map it.
    # The example `AirPassengersStatic` implies it can take string unique_id and features.
    # Let's create a categorical version of unique_id for safety.
    final_df["unique_id_cat"] = final_df["unique_id"].astype("category").cat.codes
    static_features_df = (
        final_df[["unique_id", "unique_id_cat"]]
        .drop_duplicates()
        .reset_index(drop=True)
    )

    # Select necessary columns for the main DataFrame
    # 'unique_id', 'ds', 'y', and all futr_exog_list columns
    cols_to_keep = ["unique_id", "ds", "y"] + futr_exog_list
    # Add hist_exog_list if any, and unique_id_cat for merging static features if needed by model
    # cols_to_keep += hist_exog_list
    # cols_to_keep.append('unique_id_cat') # Not strictly needed in main df if static_df is used correctly

    final_df = final_df[cols_to_keep]

    # Ensure 'ds' is datetime
    final_df["ds"] = pd.to_datetime(final_df["ds"])

    # Sort by unique_id and ds, as expected by NeuralForecast
    final_df = final_df.sort_values(["unique_id", "ds"]).reset_index(drop=True)

    print(f"Final DataFrame shape: {final_df.shape}")
    print(f"Static Features DataFrame shape: {static_features_df.shape}")
    print(f"Future Exogenous Features: {futr_exog_list}")

    return final_df, static_features_df, futr_exog_list, hist_exog_list, stat_exog_list


if __name__ == "__main__":
    print("--- Testing N-BEATSx Data Preparation ---")

    # Adjust paths if running from a different directory than project root
    # This logic is for local testing of the script, not for the subtask execution
    import os

    if os.getcwd().endswith("src/nbeatsx") or os.getcwd().endswith("src\nbeatsx"):
        PROJECT_ROOT = "../.."
    elif os.getcwd().endswith("src"):
        PROJECT_ROOT = ".."
    else:
        PROJECT_ROOT = "."

    # Update global paths for local testing if necessary
    # This is a simplified way; a config file or args would be better for production
    _original_building_a_data = BUILDING_A_DATA
    BUILDING_A_DATA = f"{PROJECT_ROOT}/{BUILDING_A_DATA}"
    BUILDING_B_DATA = f"{PROJECT_ROOT}/{BUILDING_B_DATA}"
    BUILDING_C_DATA = f"{PROJECT_ROOT}/{BUILDING_C_DATA}"
    BUILDING_D_DATA = f"{PROJECT_ROOT}/{BUILDING_D_DATA}"
    HOLIDAYS_PATH = f"{PROJECT_ROOT}/{HOLIDAYS_PATH}"
    AIR_TEMP_PATH = f"{PROJECT_ROOT}/{AIR_TEMP_PATH}"
    HUMIDITY_PATH = f"{PROJECT_ROOT}/{HUMIDITY_PATH}"
    INSOLATION_PATH = f"{PROJECT_ROOT}/{INSOLATION_PATH}"

    # Since we can't actually load data in the test, we'll mostly check structure
    # In a real test, you'd mock the load_building_data etc. or use dummy CSVs.

    # Create dummy files for testing if they don't exist (won't run in agent's env)
    # For local testing only:
    # DUMMY_FILES_CREATED = False
    # if not os.path.exists(BUILDING_A_DATA) and PROJECT_ROOT == ".": # Only create if in project root and file missing
    #     print("Creating dummy data files for local testing...")
    #     DUMMY_FILES_CREATED = True
    #     os.makedirs("data/cooling_load_calculated", exist_ok=True)
    #     os.makedirs("data/hk_weather", exist_ok=True)
    #     pd.DataFrame({'record_timestamp': pd.to_datetime(['01/01/2024 00:00'], format="%d/%m/%Y %H:%M"), 'cooling_load_1': [10]}).to_csv(BUILDING_A_DATA, index=False)
    #     pd.DataFrame({'record_timestamp': pd.to_datetime(['01/01/2024 00:00'], format="%d/%m/%Y %H:%M"), 'cooling_load_1': [10]}).to_csv(BUILDING_B_DATA, index=False)
    #     pd.DataFrame({'record_timestamp': pd.to_datetime(['01/01/2024 00:00'], format="%d/%m/%Y %H:%M"), 'cooling_load_1': [10]}).to_csv(BUILDING_C_DATA, index=False)
    #     pd.DataFrame({'record_timestamp': pd.to_datetime(['01/01/2024 00:00'], format="%d/%m/%Y %H:%M"), 'cooling_load_1': [10]}).to_csv(BUILDING_D_DATA, index=False)
    #     pd.DataFrame({'date': pd.to_datetime(['2024-01-01']), 'is_public_holiday': [1]}).to_csv(HOLIDAYS_PATH, index=False)
    #     pd.DataFrame({'Date time': ['202401010000'], 'Automatic Weather Station': ['Sha Tin'], 'Air Temperature(degree Celsius)': [20]}).to_csv(AIR_TEMP_PATH, index=False)
    #     pd.DataFrame({'Date time': ['202401010000'], 'Automatic Weather Station': ['Sha Tin'], 'Relative Humidity(percent)':[60]}).to_csv(HUMIDITY_PATH, index=False)
    #     pd.DataFrame({'Date time': ['202401010000'], 'Automatic Weather Station': ["King's Park"],
    #                   'Global Solar Radiation(watt/square meter)': [0], 'Direct Solar Radiation(watt/square meter)':[0],
    #                   'Diffuse Radiation(watt/square meter)':[0]}).to_csv(INSOLATION_PATH, index=False)

    df_main, df_static, futr_exog, hist_exog, stat_exog = prepare_nbeatsx_data(
        building_ids=["A"],  # Test with one building to speed up if files are large
        min_date="2024-01-01 00:00:00",
        max_date="2024-01-05 23:00:00",  # Short period for test
    )

    print("\n--- Output of prepare_nbeatsx_data (testing) ---")
    print("Main DataFrame head:")
    print(df_main.head())
    print(f"Main DataFrame shape: {df_main.shape}")
    print(f"Main DataFrame columns: {df_main.columns.tolist()}")
    print("\nStatic Features DataFrame head:")
    print(df_static.head())
    print(f"Static Features DataFrame shape: {df_static.shape}")
    print(f"Static Features DataFrame columns: {df_static.columns.tolist()}")
    print(f"\nFuture Exogenous Features: {futr_exog}")
    print(f"Historical Exogenous Features: {hist_exog}")
    print(f"Static Exogenous Features (as named in list): {stat_exog}")

    # Basic checks (more would be needed with actual data)
    if not df_main.empty:
        assert "unique_id" in df_main.columns
        assert "ds" in df_main.columns
        assert "y" in df_main.columns
        assert pd.api.types.is_datetime64_any_dtype(df_main["ds"])
        for col in futr_exog:
            assert col in df_main.columns, (
                f"Future exogenous column {col} missing in main_df"
            )
    else:
        print("Warning: Main DataFrame is empty in test output.")

    if not df_static.empty:
        assert "unique_id" in df_static.columns
        assert (
            "unique_id_cat" in df_static.columns
        )  # This is the identified static feature
        assert stat_exog == ["unique_id_cat"]
    else:
        print("Warning: Static DataFrame is empty in test output.")

    # if DUMMY_FILES_CREATED: # Basic cleanup for local test files
    #     print("Cleaning up dummy data files...")
    #     os.remove(BUILDING_A_DATA) # etc. for all dummy files

    # Restore original global paths if they were changed for local testing
    BUILDING_A_DATA = _original_building_a_data
    # ... restore other paths if necessary

    print("\n--- N-BEATSx Data Preparation Test Complete ---")
