import pandas as pd
from dataclasses import dataclass
import os
import logging
from src.config import Config


@dataclass
class MeterData:
    name: str
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp


MIN_SERIES_LENGTH = 48  # Define a suitable minimum series length for XGBoost
GAP_THRESHOLD = 24  # hours
WEATHER_GAP_INTERPOLATE_THRESHOLD = 1  # hours - interpolate gaps up to this size
WEATHER_GAP_WARNING_THRESHOLD = 2  # hours - warn about gaps larger than this
MAX_INTERNAL_ZEROS = 4 * 24  # hours
MIN_DURATION_DAYS = 60  # Define a suitable minimum duration for XGBoost, e.g., 30 days

logger = logging.getLogger(__name__)


def filter_series_by_data_quality(
    df: pd.DataFrame, max_internal_zeros: int, min_duration_days: int
) -> pd.DataFrame:
    """
    Filters time series based on data quality rules:
    1. Trims leading and trailing zeros.
    2. Removes series with long consecutive internal zeros.
    3. Removes series that are shorter than a minimum duration after trimming.
    """
    processed_groups = []
    initial_series_count = df["unique_id"].nunique()

    # Sort by unique_id and timestamp to ensure correct processing
    df = df.sort_values(["unique_id", "ds"])

    for unique_id, group in df.groupby("unique_id"):
        # Find indices of non-zero values (use a small epsilon for float comparison)
        non_zero_indices = group.index[group["total_cooling_load"] > 1e-6]

        if non_zero_indices.empty:
            logger.debug(f"Discarding {unique_id}: series contains only zeros.")
            continue

        # 1. Trim leading/trailing zeros
        first_valid_index = non_zero_indices[0]
        last_valid_index = non_zero_indices[-1]
        trimmed_group = group.loc[first_valid_index:last_valid_index].copy()

        # 2. Check for long internal zero stretches
        is_zero = trimmed_group["total_cooling_load"] < 1e-6
        zero_change_blocks = (is_zero != is_zero.shift()).cumsum()
        block_sizes = trimmed_group.groupby(zero_change_blocks)[
            "total_cooling_load"
        ].transform("size")

        max_consecutive_zeros = 0
        if is_zero.any():
            max_consecutive_zeros = block_sizes[is_zero].max()

        if max_consecutive_zeros > max_internal_zeros:
            logger.debug(
                f"Discarding {unique_id}: found internal zero stretch of size "
                f"{max_consecutive_zeros} > {max_internal_zeros}."
            )
            continue

        # 3. Check duration
        duration = trimmed_group["ds"].max() - trimmed_group["ds"].min()
        if duration < pd.Timedelta(days=min_duration_days):
            logger.debug(
                f"Discarding {unique_id}: data duration {duration} is less than {min_duration_days} days."
            )
            continue

        processed_groups.append(trimmed_group)

    if not processed_groups:
        logger.warning("No series passed the quality filters.")
        return pd.DataFrame(columns=df.columns)

    result_df = pd.concat(processed_groups)
    final_series_count = result_df["unique_id"].nunique()
    logger.info(
        f"Kept {final_series_count}/{initial_series_count} series after quality filtering."
    )

    return result_df


def split_series_at_gaps(
    df: pd.DataFrame, gap_threshold: int, min_length: int
) -> pd.DataFrame:
    """
    Splits time series with long gaps of NaN values into multiple series.
    Fills short gaps using forward fill.
    Removes series that are too short after splitting.
    """
    processed_dfs = []
    for meter_id in df["unique_id"].unique():
        meter_df = df[df["unique_id"] == meter_id].copy().sort_values("ds")

        meter_df["is_na"] = meter_df["total_cooling_load"].isna()
        meter_df["na_block"] = (meter_df["is_na"] != meter_df["is_na"].shift()).cumsum()
        meter_df["na_block_size"] = meter_df.groupby("na_block")["is_na"].transform(
            "size"
        )

        is_long_gap = meter_df["is_na"] & (meter_df["na_block_size"] > gap_threshold)
        meter_df["segment"] = (
            is_long_gap.shift(1, fill_value=False) & ~is_long_gap
        ).cumsum()
        meter_df = meter_df[~is_long_gap]

        if meter_df.empty:
            continue

        meter_df["unique_id"] = (
            meter_df["unique_id"] + "_seg" + meter_df["segment"].astype(str)
        )

        meter_df["total_cooling_load"] = meter_df.groupby("unique_id")[
            "total_cooling_load"
        ].transform(lambda x: x.ffill())
        meter_df.dropna(subset=["total_cooling_load"], inplace=True)

        processed_dfs.append(
            meter_df.drop(columns=["is_na", "na_block", "na_block_size", "segment"])
        )

    if not processed_dfs:
        return pd.DataFrame(columns=df.columns)

    result_df = pd.concat(processed_dfs)
    series_lengths = result_df.groupby("unique_id").size()
    valid_series = series_lengths[series_lengths >= min_length].index
    result_df = result_df[result_df["unique_id"].isin(valid_series)]

    return result_df


def handle_weather_missing_timestamps(weather_df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing timestamps in weather data by:
    1. Detecting gaps in hourly timestamps
    2. Interpolating small gaps (up to WEATHER_GAP_INTERPOLATE_THRESHOLD hours)
    3. Flagging larger gaps for awareness
    Returns the processed weather dataframe with filled timestamps.
    """
    processed_dfs = []

    for col in Config.EXO_WEATHER_COLUMNS:
        if col not in weather_df.columns:
            raise ValueError(
                f"Weather column '{col}' not found in weather data. "
                "Ensure Config.WEATHER_COLUMN_MAPPING is correctly set."
            )

    for site_id in weather_df["site_id"].unique():
        site_df = weather_df[weather_df["site_id"] == site_id].copy().sort_values("ds")
        start_time = site_df["ds"].min()
        end_time = site_df["ds"].max()
        complete_range = pd.date_range(start=start_time, end=end_time, freq="h")
        complete_df = pd.DataFrame({"ds": complete_range, "site_id": site_id})
        merged_site_df = pd.merge(
            complete_df, site_df, on=["ds", "site_id"], how="left"
        )

        # Use Config.WEATHER_COLUMNS_TO_USE for checking and interpolation
        missing_mask = merged_site_df[Config.EXO_WEATHER_COLUMNS].isna().all(axis=1)

        if missing_mask.any():
            gap_groups = (~missing_mask).cumsum()[missing_mask]
            gap_sizes = gap_groups.value_counts().sort_index()
            total_missing = missing_mask.sum()
            logger.info(
                f"Site {site_id}: Found {total_missing} missing weather timestamps"
            )
            for gap_id, gap_size in gap_sizes.items():
                if gap_size > WEATHER_GAP_WARNING_THRESHOLD:
                    gap_indices = gap_groups[gap_groups == gap_id].index
                    gap_start = merged_site_df.loc[gap_indices[0], "ds"]
                    gap_end = merged_site_df.loc[gap_indices[-1], "ds"]
                    logger.warning(
                        f"Site {site_id}: Large weather data gap of {gap_size} hours from {gap_start} to {gap_end}"
                    )
                # else:
                #     logger.info(
                #         f"Site {site_id}: Small weather gap of {gap_size} hours (will interpolate)"
                #     )

        for col in Config.EXO_WEATHER_COLUMNS:
            if (
                col in merged_site_df.columns
            ):  # Ensure column exists before interpolating
                merged_site_df[col] = merged_site_df[col].interpolate(
                    method="linear",
                    limit=WEATHER_GAP_INTERPOLATE_THRESHOLD,
                    limit_area="inside",
                )
        processed_dfs.append(merged_site_df)

    if not processed_dfs:
        return weather_df

    result_df = pd.concat(processed_dfs, ignore_index=True)
    remaining_missing = result_df[Config.EXO_WEATHER_COLUMNS].isna().sum().sum()
    if len(Config.EXO_WEATHER_COLUMNS) > 0:
        total_values = len(result_df) * len(Config.EXO_WEATHER_COLUMNS)
        if total_values > 0:
            logger.info(
                f"Weather data processing complete. Remaining missing values: {remaining_missing}/{total_values} "
                f"({remaining_missing / total_values * 100:.2f}%)"
            )
        else:
            logger.info("Weather data processing complete. No values to process.")
    else:
        logger.info(
            "Weather data processing complete. No weather columns specified in Config."
        )

    return result_df


FORCE_OVERRIDE_PREPROCESSING = False  # Control reprocessing of chilled water data
BDGP2_PREPROCESSED_CHILLEDWATER_PATH = (
    "data/bdg2/chilledwater_long_cleaned_for_xgboost.csv"
)
BDGP2_CHILLEDWATER_PATH = "data/bdg2/chilledwater_cleaned.csv"  # Source data
BDGP2_WEATHER_PATH = "data/bdg2/weather.csv"  # Source weather data


def preprocess_bdgp2_data():
    """
    Loads and preprocesses BDGP2 data for XGBoost training.
    - Loads chilled water data, performs cleaning and quality filtering.
    - Loads weather data, focusing only on columns specified in Config.WEATHER_COLUMNS_TO_USE.
    - Merges chilled water and weather data.
    - Returns a DataFrame with 'building_id', 'record_timestamp' (DatetimeIndex), 'total_cooling_load',
      and selected weather features.
    """
    if FORCE_OVERRIDE_PREPROCESSING or not os.path.exists(
        BDGP2_PREPROCESSED_CHILLEDWATER_PATH
    ):
        logger.info(
            f"Preprocessing BDGP2 chilled water data from: {BDGP2_CHILLEDWATER_PATH}"
        )
        chilled_water_df = pd.read_csv(
            BDGP2_CHILLEDWATER_PATH, parse_dates=["timestamp"]
        )

        meter_columns = [col for col in chilled_water_df.columns if col != "timestamp"]
        meter_data_dict: dict[str, MeterData] = {}

        for meter in meter_columns:
            first_row = chilled_water_df[meter].first_valid_index()
            last_row = chilled_water_df[meter].last_valid_index()
            if first_row is None or last_row is None:
                chilled_water_df.drop(columns=[meter], inplace=True)
                continue
            first_timestamp = chilled_water_df.at[first_row, "timestamp"]
            last_timestamp = chilled_water_df.at[last_row, "timestamp"]
            if not isinstance(first_timestamp, pd.Timestamp) or not isinstance(
                last_timestamp, pd.Timestamp
            ):
                logger.error(
                    f"Invalid timestamp for meter {meter}: {first_timestamp}, {last_timestamp}"
                )
                # Decide how to handle: skip meter, raise error, etc. Here, we'll skip.
                chilled_water_df.drop(columns=[meter], inplace=True)
                continue
            meter_data_dict[meter] = MeterData(meter, first_timestamp, last_timestamp)

        # Update meter_columns after potential drops
        meter_columns = [col for col in chilled_water_df.columns if col != "timestamp"]

        chilled_water_long_df = chilled_water_df.melt(
            id_vars=["timestamp"],
            var_name="unique_id",
            value_name="total_cooling_load",  # Renamed to total_cooling_load
        )
        chilled_water_long_df.rename(columns={"timestamp": "ds"}, inplace=True)
        logger.info(
            f"BDGP2 data melted to long format: {len(chilled_water_long_df)} rows"
        )

        first_ts_map = {m: data.first_timestamp for m, data in meter_data_dict.items()}
        last_ts_map = {m: data.last_timestamp for m, data in meter_data_dict.items()}
        chilled_water_long_df["first_ts"] = chilled_water_long_df["unique_id"].map(
            first_ts_map
        )
        chilled_water_long_df["last_ts"] = chilled_water_long_df["unique_id"].map(
            last_ts_map
        )

        mask = (chilled_water_long_df["ds"] >= chilled_water_long_df["first_ts"]) & (
            chilled_water_long_df["ds"] <= chilled_water_long_df["last_ts"]
        )
        chilled_water_long_df = chilled_water_long_df[mask].drop(
            columns=["first_ts", "last_ts"]
        )
        logger.info(
            f"Rows after filtering for valid date ranges: {len(chilled_water_long_df)}"
        )

        chilled_water_long_df = split_series_at_gaps(
            chilled_water_long_df, GAP_THRESHOLD, MIN_SERIES_LENGTH
        )
        logger.info(f"Rows after splitting at gaps: {len(chilled_water_long_df)}")

        chilled_water_long_df = filter_series_by_data_quality(
            chilled_water_long_df, MAX_INTERNAL_ZEROS, MIN_DURATION_DAYS
        )
        logger.info(f"Rows after quality filtering: {len(chilled_water_long_df)}")

        chilled_water_long_df[["site_id", "site_type"]] = chilled_water_long_df[
            "unique_id"
        ].str.extract(r"^([^_]+)_([^_]+)_")

        chilled_water_long_df.to_csv(BDGP2_PREPROCESSED_CHILLEDWATER_PATH, index=False)
        logger.info(
            f"Preprocessed BDGP2 chilled water data saved to: {BDGP2_PREPROCESSED_CHILLEDWATER_PATH}"
        )
    else:
        logger.info(
            f"Loading preprocessed BDGP2 chilled water data from: {BDGP2_PREPROCESSED_CHILLEDWATER_PATH}"
        )
        chilled_water_long_df = pd.read_csv(
            BDGP2_PREPROCESSED_CHILLEDWATER_PATH, parse_dates=["ds"]
        )

    logger.info(f"Loading BDGP2 weather data from: {BDGP2_WEATHER_PATH}")
    weather_df = pd.read_csv(BDGP2_WEATHER_PATH, parse_dates=["timestamp"])
    weather_df.rename(columns={"timestamp": "ds"}, inplace=True)

    # Ensure only specified weather columns are used, plus ds and site_id for merging
    cols_to_keep = ["ds", "site_id"] + [
        col for col in Config.WEATHER_COLUMN_MAPPING if col in weather_df.columns
    ]
    # check if all columns in Config.WEATHER_COLUMNS_TO_USE are in weather_df.columns
    for col in Config.WEATHER_COLUMN_MAPPING:
        if col not in weather_df.columns:
            logger.warning(
                f"Weather column '{col}' from Config.WEATHER_COLUMNS_TO_USE not found in weather data. It will be ignored."
            )

    weather_df = weather_df[
        list(set(cols_to_keep))
    ]  # Use set to avoid duplicate columns if site_id/ds were in WEATHER_COLUMNS_TO_USE

    # rename weather columns to match Config.WEATHER_COLUMN_MAPPING
    weather_df.rename(columns=Config.WEATHER_COLUMN_MAPPING, inplace=True)

    logger.info("Processing BDGP2 weather data for missing timestamps...")
    weather_df = handle_weather_missing_timestamps(
        weather_df
    )  # Uses Config.WEATHER_COLUMNS_TO_USE internally

    # Forward fill remaining NaNs in selected weather data
    # if Config.WEATHER_COLUMNS_TO_USE:
    #     weather_df[Config.WEATHER_COLUMNS_TO_USE] = weather_df.groupby("site_id")[
    #         Config.WEATHER_COLUMNS_TO_USE
    #     ].ffill()

    logger.info("Merging BDGP2 chilled water and weather data...")
    merged_df = pd.merge(
        chilled_water_long_df,
        weather_df,  # Already filtered to relevant columns
        on=["ds", "site_id"],
        how="inner",  # Inner join to keep only timestamps with both load and weather
    )
    logger.info(
        f"BDGP2 data merged. Total rows: {len(merged_df)}, Unique IDs: {merged_df['unique_id'].nunique()}"
    )

    # Set ds as index for compatibility with feature engineering
    merged_df = merged_df.set_index("ds").sort_index()

    # Drop site_type as it's not typically used directly in this XGBoost setup unless one-hot encoded
    # and specified in feature engineering. For now, keeping it simple.
    if "site_type" in merged_df.columns:
        merged_df = merged_df.drop(columns=["site_type"])
    if (
        "site_id" in merged_df.columns
    ):  # site_id might be useful for grouped processing later, but not for a single global model directly
        merged_df = merged_df.drop(columns=["site_id"])

    # Rename ds to record_timestamp, unique_id to building_id
    merged_df.rename(columns=Config.OTHER_COLUMN_MAPPING, inplace=True)

    merged_df["building_id"] = merged_df["building_id"].astype("category")

    return merged_df


if __name__ == "__main__":
    # Configure basic logging for direct script execution
    log_filename = f"logs/data_preprocessing_bdgp2_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
    os.makedirs("logs", exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(),
        ],
    )
    logger.info(
        "--- Running BDGP2 Data Preprocessing for XGBoost (Direct Script Execution) ---"
    )

    # Example: Accessing a config value if needed for paths, etc.
    # This assumes your Config class is setup correctly.
    # For example, if Config defines BDGP2_CHILLEDWATER_PATH and BDGP2_WEATHER_PATH
    # they would be used by preprocess_bdgp2_data()

    # Since data files are not in the repo, this will likely fail on file loading.
    # This __main__ block is for demonstrating structure and for local testing by users with data.
    try:
        final_bdgp2_df = preprocess_bdgp2_data()
        logger.info(
            f"Successfully preprocessed BDGP2 data. Shape: {final_bdgp2_df.shape}"
        )
        logger.info(f"Columns: {final_bdgp2_df.columns.tolist()}")
        logger.info(f"First 5 rows:\n{final_bdgp2_df.head()}")

        # Check for NaNs in critical columns
        logger.info(
            f"NaNs in total_cooling_load: {final_bdgp2_df['total_cooling_load'].isna().sum()}"
        )
        for col in Config.EXO_WEATHER_COLUMNS:
            if col in final_bdgp2_df.columns:
                logger.info(f"NaNs in {col}: {final_bdgp2_df[col].isna().sum()}")

    except FileNotFoundError as e:
        logger.error(
            f"Data file not found: {e}. Please ensure data paths are correct and files exist."
        )
    except Exception as e:
        logger.error(f"An error occurred during preprocessing: {e}", exc_info=True)

    logger.info("--- BDGP2 Data Preprocessing Script Finished ---")
