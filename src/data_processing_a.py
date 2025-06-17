import pandas as pd
import numpy as np
from typing import Tuple, Optional


def load_data(file_path: str) -> pd.DataFrame:
    """Loads data for Building A from the given file path."""
    print(f"Loading data from: {file_path}")

    df = pd.read_csv(
        file_path,
        parse_dates=["record_timestamp"],
        index_col="record_timestamp",
    )

    # Ensure proper DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index, format="%d/%m/%Y %H:%M", errors="coerce")

    # Sort chronologically
    df = df.sort_index()

    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Date range: {df.index.min()} to {df.index.max()}")

    return df


def initial_preprocess(
    df: pd.DataFrame,
    feature_keywords: list,
    missing_value_strategy: str,
    outlier_method: str,
) -> pd.DataFrame:
    """
    Performs initial preprocessing with proper time series index handling.
    """
    print("Performing initial preprocessing...")

    # Feature Selection
    selected_columns = [
        col for col in df.columns if any(keyword in col for keyword in feature_keywords)
    ]
    if not selected_columns:
        raise ValueError(f"No columns found with keywords: {feature_keywords}")

    processed_df = df[selected_columns].copy()
    print(f"  Selected features: {selected_columns}")

    # Ensure chronological sorting
    processed_df = processed_df.sort_index()

    # Check for and handle time series regularity
    processed_df = _ensure_regular_frequency(processed_df)

    # Handle missing values
    processed_df = _handle_missing_values(processed_df, missing_value_strategy)

    # Handle outliers
    processed_df = _handle_outliers(processed_df, outlier_method)

    # Final validation of time series properties
    _validate_time_series_index(processed_df)

    print("Initial preprocessing complete.")
    return processed_df


def _ensure_regular_frequency(df: pd.DataFrame) -> pd.DataFrame:
    """Ensures the DataFrame has a regular frequency that statsmodels can work with."""
    print("  Ensuring regular time series frequency...")

    # Try to infer frequency
    inferred_freq = pd.infer_freq(df.index)  # type: ignore
    print(f"    Inferred frequency: {inferred_freq}")

    if inferred_freq is None:
        # Try to determine the most common interval
        time_diffs = df.index.to_series().diff().dropna()
        most_common_diff = time_diffs.mode()[0]

        # Convert to frequency string (assuming hourly data based on your use case)
        if most_common_diff == pd.Timedelta(hours=1):
            target_freq = "H"
        elif most_common_diff == pd.Timedelta(minutes=30):
            target_freq = "30min"
        elif most_common_diff == pd.Timedelta(minutes=15):
            target_freq = "15min"
        else:
            print(
                f"    Warning: Irregular frequency detected. Most common interval: {most_common_diff}"
            )
            target_freq = "H"  # Default to hourly

        print(f"    Setting frequency to: {target_freq}")

        # Resample to ensure regular frequency
        df_resampled = df.asfreq(target_freq)

        # Check if resampling introduced many NaNs
        missing_pct = df_resampled.isnull().sum().sum() / (
            df_resampled.shape[0] * df_resampled.shape[1]
        )
        if missing_pct > 0.1:  # If more than 10% missing after resampling
            print(
                f"    Warning: Resampling introduced {missing_pct:.2%} missing values"
            )

        return df_resampled
    else:
        # Set the frequency explicitly
        df.index.freq = inferred_freq  # type: ignore
        return df


def _handle_missing_values(df: pd.DataFrame, strategy: str) -> pd.DataFrame:
    """Handle missing values with the specified strategy."""
    print(f"  Handling missing values using {strategy}...")

    missing_before = df.isnull().sum().sum()

    if strategy == "forward-fill":
        df = df.ffill()
        # Handle any remaining leading NaNs
        df = df.bfill()
    elif strategy == "interpolation":
        df = df.interpolate(method="time")
        # Handle any remaining NaNs at edges
        df = df.ffill().bfill()
    else:
        raise ValueError(f"Unknown missing value strategy: {strategy}")

    missing_after = df.isnull().sum().sum()
    print(f"    Missing values before: {missing_before}, after: {missing_after}")

    return df


def _handle_outliers(df: pd.DataFrame, method: str) -> pd.DataFrame:
    """Handle outliers using the specified method."""
    print(f"  Handling outliers using {method}...")

    if method == "iqr":
        for col in df.columns:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR

            outliers_before = ((df[col] < lower_bound) | (df[col] > upper_bound)).sum()
            df[col] = df[col].clip(lower_bound, upper_bound)

            if outliers_before > 0:
                print(f"    {col}: clipped {outliers_before} outliers")

    elif method == "z-score":
        for col in df.columns:
            z_scores = np.abs((df[col] - df[col].mean()) / df[col].std())
            outliers_before = (z_scores > 3).sum()

            # Cap outliers at 3 standard deviations
            mean_val = df[col].mean()
            std_val = df[col].std()
            df[col] = df[col].clip(mean_val - 3 * std_val, mean_val + 3 * std_val)

            if outliers_before > 0:
                print(f"    {col}: clipped {outliers_before} outliers")

    return df


def _validate_time_series_index(df: pd.DataFrame) -> None:
    """Validate that the DataFrame has a proper time series index for statsmodels."""
    print("  Validating time series index...")

    # Check if index is DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError("Index must be a DatetimeIndex")

    # Check if frequency is set
    if df.index.freq is None:
        print("    Warning: No frequency set on index")
    else:
        print(f"    Index frequency: {df.index.freq}")

    # Check for duplicates
    if df.index.duplicated().any():
        raise ValueError("Duplicate timestamps found in index")

    print("    Time series index validation complete")


def time_series_split(
    df: pd.DataFrame, test_size: float, validation_size: float = 0.0
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], pd.DataFrame]:
    """
    Splits time series data into train, validation, and test sets.
    Preserves the time series index properties.
    """
    print("Splitting data into train, validation, and test sets...")

    n_obs = len(df)
    n_test = int(n_obs * test_size)

    if validation_size > 0:
        n_val = int(n_obs * validation_size)
        n_train = n_obs - n_test - n_val

        if n_train <= 0:
            raise ValueError(
                "Not enough data for train/validation/test split with given sizes."
            )

        train_df = df.iloc[:n_train].copy()
        val_df = df.iloc[n_train : n_train + n_val].copy()
        test_df = df.iloc[n_train + n_val :].copy()

        # Ensure frequency is preserved
        for split_df in [train_df, val_df, test_df]:
            if df.index.freq is not None:  # type: ignore
                split_df.index.freq = df.index.freq  # type: ignore

        print(
            f"  Train: {len(train_df)}, Validation: {len(val_df)}, Test: {len(test_df)}"
        )
        return train_df, val_df, test_df
    else:
        n_train = n_obs - n_test
        if n_train <= 0:
            raise ValueError(
                "Not enough data for train/test split with given test_size."
            )

        train_df = df.iloc[:n_train].copy()
        test_df = df.iloc[n_train:].copy()

        # Ensure frequency is preserved
        for split_df in [train_df, test_df]:
            if df.index.freq is not None:  # type: ignore
                split_df.index.freq = df.index.freq  # type: ignore

        print(f"  Train: {len(train_df)}, Test: {len(test_df)}")
        return train_df, None, test_df
