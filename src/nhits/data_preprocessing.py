import pandas as pd
from dataclasses import dataclass
import os
import logging


@dataclass
class MeterData:
    name: str
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp


WEATHER_COLUMNS_TO_USE = ["airTemperature", "windSpeed"]  # dewTemperature
MIN_SERIES_LENGTH = 48  # 2 * horizon from the training script
GAP_THRESHOLD = 24  # hours
WEATHER_GAP_INTERPOLATE_THRESHOLD = 1  # hours - interpolate gaps up to this size
WEATHER_GAP_WARNING_THRESHOLD = 2  # hours - warn about gaps larger than this

logger = logging.getLogger(__name__)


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

        # Create a segment ID that increments for each long gap
        meter_df["is_na"] = meter_df["y"].isna()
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

        meter_df["y"] = meter_df.groupby("unique_id")["y"].transform(
            lambda x: x.ffill()
        )
        meter_df.dropna(subset=["y"], inplace=True)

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

    for site_id in weather_df["site_id"].unique():
        site_df = weather_df[weather_df["site_id"] == site_id].copy().sort_values("ds")

        # Create a complete hourly range for this site
        start_time = site_df["ds"].min()
        end_time = site_df["ds"].max()
        complete_range = pd.date_range(start=start_time, end=end_time, freq="h")

        # Create a complete dataframe with all hourly timestamps
        complete_df = pd.DataFrame(
            {
                "ds": complete_range,
                "site_id": site_id,
            }
        )

        # Merge with existing data to identify missing timestamps
        merged_site_df = pd.merge(
            complete_df, site_df, on=["ds", "site_id"], how="left"
        )

        # Identify gaps
        missing_mask = merged_site_df[WEATHER_COLUMNS_TO_USE].isna().all(axis=1)

        if missing_mask.any():
            # Find consecutive gaps
            gap_groups = (~missing_mask).cumsum()[missing_mask]
            gap_sizes = gap_groups.value_counts().sort_index()

            total_missing = missing_mask.sum()
            logger.info(f"Site {site_id}: Found {total_missing} missing timestamps")

            # Report gap statistics
            for gap_id, gap_size in gap_sizes.items():
                if gap_size > WEATHER_GAP_WARNING_THRESHOLD:
                    # Find the timestamps for this gap
                    gap_indices = gap_groups[gap_groups == gap_id].index
                    gap_start = merged_site_df.loc[gap_indices[0], "ds"]
                    gap_end = merged_site_df.loc[gap_indices[-1], "ds"]
                    logger.warning(
                        f"Site {site_id}: Large gap of {gap_size} hours from {gap_start} to {gap_end}"
                    )
                else:
                    logger.info(
                        f"Site {site_id}: Small gap of {gap_size} hours (will interpolate)"
                    )

        # Interpolate small gaps only
        for col in WEATHER_COLUMNS_TO_USE:
            # Use pandas interpolate with limit to only fill small gaps
            merged_site_df[col] = merged_site_df[col].interpolate(
                method="linear",
                limit=WEATHER_GAP_INTERPOLATE_THRESHOLD,
                limit_area="inside",
            )

        processed_dfs.append(merged_site_df)

    if not processed_dfs:
        return weather_df

    result_df = pd.concat(processed_dfs, ignore_index=True)

    # Log final statistics
    remaining_missing = result_df[WEATHER_COLUMNS_TO_USE].isna().sum().sum()
    total_values = len(result_df) * len(WEATHER_COLUMNS_TO_USE)
    logger.info(
        f"Weather data processing complete. Remaining missing values: {remaining_missing}/{total_values} "
        f"({remaining_missing / total_values * 100:.2f}%)"
    )

    return result_df


def main():
    long_df_file = "data/bdg2/chilledwater_long_cleaned.csv"

    if not os.path.exists(long_df_file):
        # Load chilled water data
        chilled_water_path = "data/bdg2/chilledwater_cleaned.csv"
        chilled_water_df = pd.read_csv(chilled_water_path, parse_dates=["timestamp"])
        logger.info(f"chilled_water_df.columns: {chilled_water_df.columns}")

        # Get all meter columns (excluding timestamp)
        meter_columns = [col for col in chilled_water_df.columns if col != "timestamp"]

        meter_data_dict: dict[str, MeterData] = {}

        # for each meter, find the first and last timestamp with data
        for meter in meter_columns:
            first_row = chilled_water_df[meter].first_valid_index()
            last_row = chilled_water_df[meter].last_valid_index()

            # if there are no valid rows, drop this meter
            if first_row is None or last_row is None:
                chilled_water_df.drop(columns=[meter], inplace=True)
                continue

            first_timestamp = chilled_water_df.at[first_row, "timestamp"]
            last_timestamp = chilled_water_df.at[last_row, "timestamp"]
            if not isinstance(first_timestamp, pd.Timestamp) or not isinstance(
                last_timestamp, pd.Timestamp
            ):
                raise ValueError(
                    f"Invalid timestamp for meter {meter}: {first_timestamp}, {last_timestamp}"
                )

            meter_data_dict[meter] = MeterData(
                meter,
                first_timestamp=first_timestamp,
                last_timestamp=last_timestamp,
            )

        # Now melt the cleaned dataframe to long format
        chilled_water_long_df = chilled_water_df.melt(
            id_vars=["timestamp"], var_name="unique_id", value_name="y"
        )
        chilled_water_long_df.rename(columns={"timestamp": "ds"}, inplace=True)

        logger.info(f"Number of rows in long format: {len(chilled_water_long_df)}")

        # 1. Build maps
        first_ts_map = {m: data.first_timestamp for m, data in meter_data_dict.items()}
        last_ts_map = {m: data.last_timestamp for m, data in meter_data_dict.items()}

        # 2. Broadcast
        chilled_water_long_df["first_ts"] = chilled_water_long_df["unique_id"].map(
            first_ts_map
        )
        chilled_water_long_df["last_ts"] = chilled_water_long_df["unique_id"].map(
            last_ts_map
        )

        # 3. One-pass filter
        mask = (chilled_water_long_df["ds"] >= chilled_water_long_df["first_ts"]) & (
            chilled_water_long_df["ds"] <= chilled_water_long_df["last_ts"]
        )
        chilled_water_long_df = chilled_water_long_df[mask].drop(
            columns=["first_ts", "last_ts"]
        )
        logger.info(
            f"Number of rows after filtering for valid date ranges: {len(chilled_water_long_df)}"
        )
        logger.info(
            "Number of rows with nan values before splitting: "
            f"{chilled_water_long_df['y'].isna().sum()}"
        )

        # Split series with long gaps and handle NaNs
        chilled_water_long_df = split_series_at_gaps(
            chilled_water_long_df,
            gap_threshold=GAP_THRESHOLD,
            min_length=MIN_SERIES_LENGTH,
        )
        logger.info(
            "Number of rows after splitting at gaps and cleaning: "
            f"{len(chilled_water_long_df)}"
        )
        logger.info(
            "Number of rows with nan values after cleaning: "
            f"{chilled_water_long_df['y'].isna().sum()}"
        )

        # Parse the site_id and site_type using str.extract with regex
        chilled_water_long_df[["site_id", "site_type"]] = chilled_water_long_df[
            "unique_id"
        ].str.extract(r"^([^_]+)_([^_]+)_")

        # save this cleaned data to a CSV file
        chilled_water_long_df.to_csv(long_df_file, index=False)
    else:
        # Load the preprocessed long format data
        chilled_water_long_df = pd.read_csv(long_df_file, parse_dates=["ds"])
        logger.info(
            f"Loaded preprocessed data with {len(chilled_water_long_df)} rows from {long_df_file}"
        )

    # Load weather data
    weather_path = "data/bdg2/weather.csv"
    weather_df = pd.read_csv(weather_path, parse_dates=["timestamp"])
    weather_df.rename(columns={"timestamp": "ds"}, inplace=True)

    # Filter weather data to only include relevant columns
    weather_df = weather_df[["ds", "site_id"] + WEATHER_COLUMNS_TO_USE]

    # Handle missing timestamps in weather data
    logger.info("Processing weather data for missing timestamps...")
    weather_df = handle_weather_missing_timestamps(weather_df)

    # forward fill remaining NaNs in weather data
    weather_df[WEATHER_COLUMNS_TO_USE] = weather_df.groupby("site_id")[
        WEATHER_COLUMNS_TO_USE
    ].ffill()

    logger.info(
        f"Number of unique site_ids in chilled water data: {chilled_water_long_df['site_id'].nunique()}"
    )

    merged_df = pd.merge(
        chilled_water_long_df,
        right=weather_df,
        on=["ds", "site_id"],
        how="inner",
    )

    logger.info(
        f"Number of unique site_ids after merging: {merged_df['site_id'].nunique()}"
    )

    return merged_df


if __name__ == "__main__":
    main()
