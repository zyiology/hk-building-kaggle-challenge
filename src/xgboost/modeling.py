import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from src.modeling import (
    nrmse,
    create_adaptive_cv_splits,
    create_stratified_temporal_splits,
    validate_fold_quality,
)
import logging

logger = logging.getLogger(__name__)


def train_xgboost_model_fold(
    X_train,
    y_train,
    X_valid=None,
    y_valid=None,
    params=None,
    num_boost_round=1000,
    early_stopping_rounds=50,
    verbose_eval=100,
    pretrained_model=None,
):
    """
    Trains an XGBoost model for a single fold of cross-validation or on all data if no validation set is provided.
    If X_valid or y_valid is None, trains on all data with no early stopping.
    """
    dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
    if X_valid is not None and y_valid is not None:
        dvalid = xgb.DMatrix(X_valid, label=y_valid, enable_categorical=True)
        evals = [(dtrain, "train"), (dvalid, "valid")]
        if pretrained_model:
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                evals=evals,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=verbose_eval,
                xgb_model=pretrained_model,
            )
        else:
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                evals=evals,
                early_stopping_rounds=early_stopping_rounds,
                verbose_eval=verbose_eval,
            )
    else:
        # No validation set: train on all data, no early stopping
        if pretrained_model:
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                verbose_eval=verbose_eval,
                xgb_model=pretrained_model,
            )
        else:
            model = xgb.train(
                params,
                dtrain,
                num_boost_round=num_boost_round,
                verbose_eval=verbose_eval,
            )
    return model


def tune_hyperparameters_xgboost(
    X_train_full,
    y_train_full,
    param_grid,
    cv_splitter=None,  # For backward compatibility
    default_params=None,
    num_boost_round=1000,
    early_stopping_rounds=50,
    min_valid_folds=2,
    handle_zero_range="skip",
    cv_strategy="adaptive",
    n_splits=5,
    test_size=None,
    pretrained_model=None,
):
    """
    Performs hyperparameter tuning for XGBoost with intelligent CV split handling.

    Args:
        X_train_full (pd.DataFrame): Full training feature set, sorted by time.
        y_train_full (pd.Series): Full training target set, sorted by time.
        param_grid (dict): Dictionary of hyperparameters to tune.
        cv_splitter (object): Deprecated. Cross-validation splitter (for backward compatibility).
        default_params (dict): Default XGBoost parameters.
        num_boost_round (int): Maximum number of boosting rounds.
        early_stopping_rounds (int): Early stopping rounds.
        min_valid_folds (int): Minimum valid folds required.
        handle_zero_range (str): How to handle zero-range validation sets.
        cv_strategy (str): CV strategy - 'adaptive', 'stratified', or 'standard'.
            - 'standard': Uses scikit-learn's TimeSeriesSplit. Simple and fast, but may yield
                          validation folds with no variance in the target (e.g., all zeros),
                          making them unsuitable for evaluation.
            - 'adaptive': (Default) Aims to find `n_splits` validation folds that have sufficient
                          variance in the target variable. It's a robust strategy against datasets
                          with long periods of inactivity (like zero cooling load).
            - 'stratified': Attempts to create folds where the validation sets have a similar
                            distribution of the target variable, leading to more consistent
                            evaluation across folds.
        n_splits (int): Number of CV splits.
        test_size (int): Size of validation set (None for auto)

    Returns:
        tuple: (best_params, results_df, best_num_boost_round)
    """
    if default_params is None:
        default_params = {}

    results = []
    best_avg_nrmse = float("inf")
    best_params_combo = None
    best_num_boost_round = num_boost_round

    grid = ParameterGrid(param_grid)
    num_combinations = len(list(grid))
    logger.info(
        f"Starting hyperparameter tuning with {num_combinations} combinations using {cv_strategy} CV..."
    )  # Ensure data is sorted by index for TimeSeriesSplit
    X_train_full = X_train_full.sort_index()
    y_train_full = y_train_full.sort_index()

    # Create CV splits based on strategy - handle backward compatibility
    if cv_splitter is not None:
        # Backward compatibility: use provided splitter
        cv_splits = [
            (train_idx, valid_idx)
            for train_idx, valid_idx in cv_splitter.split(X_train_full)
        ]
        cv_strategy = "standard"  # Force validation for old interface
        logger.info(f"Using provided cv_splitter with {len(cv_splits)} splits")
    elif cv_strategy == "adaptive":
        cv_splits = create_adaptive_cv_splits(
            X_train_full, y_train_full, n_splits, test_size
        )
    elif cv_strategy == "stratified":
        cv_splits = create_stratified_temporal_splits(
            X_train_full, y_train_full, n_splits, test_size
        )
    elif cv_strategy == "standard":
        # Standard TimeSeriesSplit but with validation
        if test_size is None:
            tscv = TimeSeriesSplit(n_splits=n_splits)
        else:
            tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
        cv_splits = [
            (train_idx, valid_idx) for train_idx, valid_idx in tscv.split(X_train_full)
        ]
    else:
        raise ValueError(f"Unknown cv_strategy: {cv_strategy}")

    logger.info(f"Using {len(cv_splits)} CV splits for evaluation")

    for i, params_to_tune in enumerate(grid):
        current_xgb_params = default_params.copy()
        current_xgb_params.update(params_to_tune)

        fold_nrmse_scores = []
        fold_best_iterations = []
        valid_folds = 0
        skipped_folds = []

        logger.info(
            f"\nTuning combination {i + 1}/{num_combinations}: {params_to_tune}"
        )

        for fold, (train_idx, valid_idx) in enumerate(cv_splits):
            X_train, X_valid = (
                X_train_full.iloc[train_idx],
                X_train_full.iloc[valid_idx],
            )
            y_train, y_valid = (
                y_train_full.iloc[train_idx],
                y_train_full.iloc[valid_idx],
            )

            # For adaptive/stratified, validation should already be done, but double-check
            if cv_strategy == "standard":
                fold_validation = validate_fold_quality(y_valid)
                if not fold_validation["is_valid"]:
                    logger.info(
                        f"  Fold {fold + 1}: SKIPPED - {fold_validation['reason']}"
                    )
                    skipped_folds.append((fold + 1, fold_validation["reason"]))
                    continue

            logger.info(
                f"  Fold {fold + 1}: Training with {len(X_train)} samples, Validating with {len(X_valid)} samples."
            )
            logger.info(
                f"    Validation target range: [{y_valid.min():.2f}, {y_valid.max():.2f}], variance: {y_valid.var():.2f}"
            )

            try:
                model = train_xgboost_model_fold(
                    X_train,
                    y_train,
                    X_valid,
                    y_valid,
                    params=current_xgb_params,
                    num_boost_round=num_boost_round,
                    early_stopping_rounds=early_stopping_rounds,
                    verbose_eval=False,
                    pretrained_model=pretrained_model,
                )

                fold_best_iterations.append(model.best_iteration)

                dvalid_pred = xgb.DMatrix(X_valid, enable_categorical=True)
                y_pred_valid = model.predict(
                    dvalid_pred, iteration_range=(0, model.best_iteration)
                )

                fold_nrmse = nrmse(
                    y_valid, y_pred_valid, handle_zero_range=handle_zero_range
                )

                if fold_nrmse is None:
                    logger.info(
                        f"  Fold {fold + 1}: SKIPPED - Zero range in validation targets"
                    )
                    skipped_folds.append(
                        (fold + 1, "Zero range handled by nrmse function")
                    )
                    continue
                elif fold_nrmse == float("inf"):
                    logger.info(
                        f"  Fold {fold + 1}: WARNING - Infinite NRMSE, skipping fold"
                    )
                    skipped_folds.append((fold + 1, "Infinite NRMSE"))
                    continue

                fold_nrmse_scores.append(fold_nrmse)
                valid_folds += 1
                logger.info(f"  Fold {fold + 1} NRMSE: {fold_nrmse:.4f}")

            except Exception as e:
                logger.info(f"  Fold {fold + 1}: ERROR - {str(e)}")
                skipped_folds.append((fold + 1, f"Training error: {str(e)}"))
                continue

        # Evaluate parameter combination
        if valid_folds < min_valid_folds:
            logger.warning(
                f"  WARNING: Only {valid_folds} valid folds (minimum required: {min_valid_folds})"
            )
            logger.info(f"  Skipped folds: {skipped_folds}")
            avg_fold_nrmse = float("inf")
            std_fold_nrmse = float("inf")
            avg_best_iterations = num_boost_round
        else:
            avg_fold_nrmse = np.mean(fold_nrmse_scores)
            std_fold_nrmse = np.std(fold_nrmse_scores)
            avg_best_iterations = int(np.mean(fold_best_iterations))

        logger.info(
            f"Combination {params_to_tune} - Valid folds: {valid_folds},"
            f" Avg NRMSE: {avg_fold_nrmse:.4f} +- {std_fold_nrmse:.4f}."
            f" Avg Best Iterations: {avg_best_iterations}"
        )

        results.append(
            {
                **params_to_tune,
                "avg_nrmse": avg_fold_nrmse,
                "std_nrmse": std_fold_nrmse,
                "valid_folds": valid_folds,
                "total_folds": len(cv_splits),
                "skipped_folds": len(skipped_folds),
                "skip_reasons": [reason for _, reason in skipped_folds]
                if skipped_folds
                else [],
                "avg_best_iterations": avg_best_iterations,
            }
        )

        if avg_fold_nrmse < best_avg_nrmse and valid_folds >= min_valid_folds:
            best_avg_nrmse = avg_fold_nrmse
            best_params_combo = params_to_tune
            best_num_boost_round = avg_best_iterations
            logger.info(
                f"New best parameters found: {best_params_combo} with Avg NRMSE: {best_avg_nrmse:.4f}"
            )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="avg_nrmse", ascending=True)

    logger.info(f"\nHyperparameter tuning finished using {cv_strategy} CV strategy.")
    if best_params_combo:
        logger.info(f"Best parameters: {best_params_combo}")
        logger.info(f"Best Average NRMSE: {best_avg_nrmse:.4f}")
    else:
        logger.info(
            "No successful parameter combination found or insufficient valid folds."
        )

    return best_params_combo, results_df, best_num_boost_round


if __name__ == "__main__":
    logger.info("--- Testing modeling.py ---")

    # Create dummy data (simulating output from feature_engineering.py)
    # Data up to end of Nov 2024 for training/tuning
    date_rng_train = pd.date_range(
        start="2024-01-01 00:00:00", end="2024-11-30 23:00:00", freq="H"
    )
    num_samples_train = len(date_rng_train)

    X_dummy_train_full = pd.DataFrame(
        {
            "feature1": np.random.rand(num_samples_train),
            "feature2": np.random.rand(num_samples_train) * 10,
            "hour_of_day": date_rng_train.hour,
            "day_of_week": date_rng_train.dayofweek,
            "month": date_rng_train.month,
            # Add some categorical features as example
            "is_weekend": date_rng_train.dayofweek.isin([5, 6]).astype("category"),
        },
        index=date_rng_train,
    )

    # Convert object columns that should be categorical
    for col in X_dummy_train_full.select_dtypes(include=["object", "bool"]).columns:
        X_dummy_train_full[col] = X_dummy_train_full[col].astype("category")

    y_dummy_train_full = pd.Series(
        np.random.rand(num_samples_train) * 100
        + 50
        + np.sin(np.linspace(0, 50, num_samples_train)) * 20,
        index=date_rng_train,
        name="total_cooling_load",
    )

    logger.info(
        f"Dummy X_train_full shape: {X_dummy_train_full.shape}, Dtypes: \n{X_dummy_train_full.dtypes}"
    )
    logger.info(f"Dummy y_train_full shape: {y_dummy_train_full.shape}")
    logger.info(f"X_train_full has NaNs: {X_dummy_train_full.isnull().sum().sum()}")
    logger.info(f"y_train_full has NaNs: {y_dummy_train_full.isnull().sum()}")

    # Define XGBoost parameters
    # These are parameters NOT being tuned, or base values
    fixed_xgb_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": 42,
        "tree_method": "hist",  # Often faster for larger datasets
        # 'enable_categorical': True # Handled by DMatrix if features are pd.Categorical
    }

    # Test single fold training
    logger.info("\n--- Testing single fold training ---")
    # Use last 20% of data as validation for this simple test
    split_idx = int(len(X_dummy_train_full) * 0.8)
    X_train_fold_test, X_valid_fold_test = (
        X_dummy_train_full.iloc[:split_idx],
        X_dummy_train_full.iloc[split_idx:],
    )
    y_train_fold_test, y_valid_fold_test = (
        y_dummy_train_full.iloc[:split_idx],
        y_dummy_train_full.iloc[split_idx:],
    )

    single_fold_params = {
        **fixed_xgb_params,
        "eta": 0.1,
        "max_depth": 5,
    }  # Example params for single fold

    try:
        model_fold_test = train_xgboost_model_fold(
            X_train_fold_test,
            y_train_fold_test,
            X_valid_fold_test,
            y_valid_fold_test,
            params=single_fold_params,
            num_boost_round=100,  # Shorter for testing
            early_stopping_rounds=10,
            verbose_eval=20,
        )
        logger.info("Single fold training successful.")
        logger.info(
            f"Model best iteration: {model_fold_test.best_iteration}, Best RMSE on validation: {model_fold_test.best_score}"
        )

        dvalid_test_pred = xgb.DMatrix(X_valid_fold_test, enable_categorical=True)
        preds = model_fold_test.predict(
            dvalid_test_pred, iteration_range=(0, model_fold_test.best_iteration)
        )
        fold_nrmse_test = nrmse(y_valid_fold_test, preds)
        logger.info(f"NRMSE on validation set for this fold: {fold_nrmse_test:.4f}")

    except Exception as e:
        logger.info(f"Error in single fold training test: {e}")
        import traceback

        traceback.print_exc()

    # Test hyperparameter tuning
    logger.info("\n--- Testing hyperparameter tuning ---")
    param_grid_test = {
        "max_depth": [3, 4],
        "eta": [0.1, 0.05],
        "subsample": [0.8],
        "colsample_bytree": [0.8],
    }

    # Using a small number of splits and smaller test_size for faster testing
    # Test size for TimeSeriesSplit means number of samples in the test set for each split
    # Ensure test_size is reasonable, e.g., a few days or weeks of hourly data
    val_days = 7  # 7 days for validation
    hourly_val_samples = val_days * 24
    tscv_test = TimeSeriesSplit(
        n_splits=2, test_size=hourly_val_samples
    )  # 2 splits for quick test

    # For faster tuning test, can use a subset of data, but ensure it's still time-ordered
    # X_dummy_tune = X_dummy_train_full.iloc[-int(len(X_dummy_train_full)*0.3):] # Use last 30% for tuning test
    # y_dummy_tune = y_dummy_train_full.loc[X_dummy_tune.index]
    # logger.info(f"Tuning with {len(X_dummy_tune)} samples for test.")
    # Using full dummy data for this test, as it's not excessively large

    try:
        best_params_found, tuning_results_df, num_boost_round = (
            tune_hyperparameters_xgboost(
                X_dummy_train_full,
                y_dummy_train_full,
                param_grid_test,
                tscv_test,
                default_params=fixed_xgb_params,  # Pass the fixed parameters
                num_boost_round=50,  # Max rounds for tuning trials (shorter for test)
                early_stopping_rounds=5,  # Early stopping for tuning trials (shorter for test)
            )
        )
        logger.info("\nHyperparameter tuning test successful.")
        if best_params_found:
            logger.info(f"Best parameters found: {best_params_found}")
        logger.info("Tuning results table (top 5):")
        logger.info(tuning_results_df.head())
    except Exception as e:
        logger.info(f"Error in hyperparameter tuning test: {e}")
        import traceback

        traceback.print_exc()
