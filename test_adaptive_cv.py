#!/usr/bin/env python3
"""
Test script to demonstrate the new adaptive CV functionality
"""

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import numpy as np
import pandas as pd
from src.xgboost.modeling import tune_hyperparameters_xgboost


def create_test_data_with_zero_periods():
    """Create test data that includes periods with all zeros"""
    # Create hourly data for 30 days
    date_rng = pd.date_range(
        start="2024-01-01 00:00:00", end="2024-01-30 23:00:00", freq="H"
    )

    # Create features
    X = pd.DataFrame(
        {
            "feature1": np.random.rand(len(date_rng)),
            "feature2": np.random.rand(len(date_rng)) * 10,
            "hour_of_day": date_rng.hour,
            "day_of_week": date_rng.dayofweek,
            "is_weekend": date_rng.dayofweek.isin([5, 6]).astype("category"),
        },
        index=date_rng,
    )

    # Create target with some zero periods (simulating nighttime cooling loads)
    y = np.random.rand(len(date_rng)) * 50 + 25

    # Set nighttime hours (0-6 AM) to zero for some days to simulate real building data
    for day in range(5, 25, 7):  # Every 7 days starting from day 5
        start_idx = day * 24
        end_idx = start_idx + 7  # First 7 hours of the day
        if end_idx < len(y):
            y[start_idx:end_idx] = 0

    y = pd.Series(y, index=date_rng, name="cooling_load")

    return X, y


def test_cv_strategies():
    """Test different CV strategies"""
    print("Creating test data with zero periods...")
    X, y = create_test_data_with_zero_periods()

    print(f"Data shape: {X.shape}")
    print(
        f"Zero values in target: {(y == 0).sum()} out of {len(y)} ({(y == 0).mean() * 100:.1f}%)"
    )

    # Simple parameter grid for testing
    param_grid = {
        "max_depth": [3, 4],
        "eta": [0.1, 0.2],
    }

    default_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": 42,
    }

    strategies = ["adaptive", "stratified", "standard"]

    for strategy in strategies:
        print(f"\n{'=' * 50}")
        print(f"Testing {strategy.upper()} CV strategy")
        print(f"{'=' * 50}")

        try:
            best_params, results_df = tune_hyperparameters_xgboost(
                X,
                y,
                param_grid=param_grid,
                default_params=default_params,
                cv_strategy=strategy,
                n_splits=3,
                test_size=48,  # 2 days of hourly data
                num_boost_round=50,
                early_stopping_rounds=10,
                min_valid_folds=2,
            )

            print(f"\n{strategy.upper()} Results:")
            print(f"Best params: {best_params}")
            print("Results summary:")
            print(
                results_df[
                    ["max_depth", "eta", "avg_nrmse", "valid_folds", "skipped_folds"]
                ].head(3)
            )

        except Exception as e:
            print(f"Error with {strategy} strategy: {e}")
            import traceback

            traceback.print_exc()


if __name__ == "__main__":
    test_cv_strategies()
