import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import warnings


def nrmse(y_true, y_pred, handle_zero_range="skip"):
    """
    Calculates Normalised Root Mean Square Error (NRMSE).

    Args:
        y_true (pd.Series or np.array): True target values.
        y_pred (pd.Series or np.array): Predicted target values.
        handle_zero_range (str): How to handle cases where y_true has zero range.
            - 'skip': Return None (to be handled by caller)
            - 'mae': Use Mean Absolute Error instead
            - 'rmse': Use unnormalized RMSE
            - 'large_penalty': Return a large penalty value

    Returns:
        float or None: NRMSE score, or None if zero range and handle_zero_range='skip'.
    """
    if not isinstance(y_true, pd.Series):
        y_true = pd.Series(y_true)
    if not isinstance(y_pred, pd.Series):
        y_pred = pd.Series(y_pred)

    y_true_max = y_true.max()
    y_true_min = y_true.min()
    # Check for zero range
    if y_true_max == y_true_min:
        if handle_zero_range == "skip":
            return None  # Caller should handle this fold appropriately
        elif handle_zero_range == "mae":
            return np.mean(np.abs(y_true - y_pred))
        elif handle_zero_range == "rmse":
            return np.sqrt(mean_squared_error(y_true, y_pred))
        elif handle_zero_range == "large_penalty":
            if np.allclose(y_true, y_pred):
                return 0.0
            else:
                return 1000.0  # Large penalty value
        else:
            raise ValueError(f"Unknown handle_zero_range option: {handle_zero_range}")
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return rmse / (y_true_max - y_true_min)

def create_grouped_temporal_splits(
    X: pd.DataFrame, y: pd.Series, group_col: str, n_splits: int = 5
) -> list[tuple[np.ndarray, np.ndarray]]:
    """
    Creates time-series cross-validation splits for grouped data.
    Ensures that each fold's validation set contains data from the same time period across all groups.
    """
    groups = X[group_col].unique()
    group_splits = {}
    for group in groups:
        group_mask = X[group_col] == group
        X_group = X[group_mask]
        tscv = TimeSeriesSplit(n_splits=n_splits)
        group_splits[group] = [
            (X_group.index[train_idx], X_group.index[valid_idx])
            for train_idx, valid_idx in tscv.split(X_group)
        ]

    combined_splits = []
    for i in range(n_splits):
        train_indices = []
        valid_indices = []
        for group in groups:
            train_idx, valid_idx = group_splits[group][i]
            train_indices.append(train_idx)
            valid_indices.append(valid_idx)

        # Combine all group‐level train/valid indices, dedupe & sort via NumPy
        train_idx_combined = np.unique(np.concatenate(train_indices))
        valid_idx_combined = np.unique(np.concatenate(valid_indices))

        # Get integer positions for slicing
        train_pos = X.index.get_indexer_for(train_idx_combined)
        valid_pos = X.index.get_indexer_for(valid_idx_combined)
        combined_splits.append((train_pos, valid_pos))

    return combined_splits



def create_adaptive_cv_splits(
    X_train_full,
    y_train_full,
    n_splits=5,
    test_size=None,
    min_valid_variance=1e-6,
    max_attempts=20,
):
    """
    Creates adaptive cross-validation splits that avoid problematic validation periods.

    Args:
        X_train_full (pd.DataFrame): Full training features
        y_train_full (pd.Series): Full training targets
        n_splits (int): Desired number of splits
        test_size (int): Size of validation set (in samples)
        min_valid_variance (float): Minimum variance required for valid fold
        max_attempts (int): Maximum attempts to find valid splits

    Returns:
        list: List of (train_idx, valid_idx) tuples for valid folds
    """
    valid_splits = []
    base_tscv = TimeSeriesSplit(
        n_splits=n_splits * 2, test_size=test_size
    )  # Generate more splits than needed

    print(f"Searching for {n_splits} valid CV splits from candidate splits...")

    for fold, (train_idx, valid_idx) in enumerate(base_tscv.split(X_train_full)):
        if len(valid_splits) >= n_splits:
            break

        y_valid = y_train_full.iloc[valid_idx]
        fold_validation = validate_fold_quality(y_valid, min_valid_variance)

        if fold_validation["is_valid"]:
            valid_splits.append((train_idx, valid_idx))
            print(
                f"  Split {len(valid_splits)}: VALID - Validation period {X_train_full.index[valid_idx[0]]} to {X_train_full.index[valid_idx[-1]]}"
            )
        else:
            print(
                f"  Candidate split {fold + 1}: SKIPPED - {fold_validation['reason']}"
            )

    if len(valid_splits) < n_splits:
        warnings.warn(
            f"Only found {len(valid_splits)} valid splits out of {n_splits} requested"
        )

    return valid_splits


def create_stratified_temporal_splits(
    X_train_full, y_train_full, n_splits=5, test_size=None, variance_threshold=1e-6
):
    """
    Creates stratified temporal splits by ensuring validation periods span different time characteristics.

    Args:
        X_train_full (pd.DataFrame): Full training features
        y_train_full (pd.Series): Full training targets
        n_splits (int): Number of splits
        test_size (int): Size of validation set in samples
        variance_threshold (float): Minimum variance for valid folds

    Returns:
        list: List of (train_idx, valid_idx) tuples
    """
    if test_size is None:
        test_size = len(X_train_full) // (n_splits + 1)

    # Identify periods with sufficient variance
    window_size = test_size
    valid_periods = []

    for start_idx in range(0, len(y_train_full) - window_size + 1, window_size // 2):
        end_idx = start_idx + window_size
        window_data = y_train_full.iloc[start_idx:end_idx]

        if validate_fold_quality(window_data, variance_threshold)["is_valid"]:
            valid_periods.append((start_idx, end_idx))

    print(f"Found {len(valid_periods)} valid periods for validation")

    # Select n_splits periods with good temporal distribution
    if len(valid_periods) < n_splits:
        selected_periods = valid_periods
    else:
        # Select periods evenly distributed across time
        indices = np.linspace(0, len(valid_periods) - 1, n_splits, dtype=int)
        selected_periods = [valid_periods[i] for i in indices]

    splits = []
    for start_idx, end_idx in selected_periods:
        train_idx = np.concatenate(
            [np.arange(0, start_idx), np.arange(end_idx, len(X_train_full))]
        )
        valid_idx = np.arange(start_idx, end_idx)
        splits.append((train_idx, valid_idx))

    return splits


def validate_fold_quality(y_valid, min_variance_threshold=1e-6):
    """
    Check if a validation fold has sufficient variance for meaningful evaluation.
    Args:
        y_valid (pd.Series): Validation target values
        min_variance_threshold (float): Minimum variance threshold
    Returns:
        dict: Validation results with 'is_valid' boolean and 'reason' string
    """
    validation_result = {"is_valid": True, "reason": ""}
    if y_valid.var() < min_variance_threshold:
        validation_result["is_valid"] = False
        validation_result["reason"] = (
            f"Low variance ({y_valid.var():.2e}) - all values approximately {y_valid.iloc[0]:.2f}"
        )
    elif (y_valid == 0).all():
        validation_result["is_valid"] = False
        validation_result["reason"] = "All validation targets are zero"
    elif len(y_valid) < 24:
        validation_result["is_valid"] = False
        validation_result["reason"] = (
            f"Validation set too small ({len(y_valid)} samples)"
        )
    return validation_result
