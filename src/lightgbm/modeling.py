import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
from src.modeling import (
    nrmse,
    create_adaptive_cv_splits,
    create_stratified_temporal_splits,
    validate_fold_quality,
)


def train_lightgbm_model_fold(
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
    Trains a LightGBM model for a single fold of cross-validation or on all data if no validation set is provided.
    If X_valid or y_valid is None, trains on all data with no early stopping.
    LightGBM handles categorical features automatically if they are of pandas 'category' dtype.
    """
    # Ensure 'objective' and 'metric' are in params, or provide defaults
    if params is None:
        params = {}
    if "objective" not in params:
        params["objective"] = "regression"  # Default for regression
    if "metric" not in params:
        params["metric"] = "rmse"  # Default metric

    # LightGBM recommends converting categorical features to int or using pandas Categorical type.
    # If X_train and X_valid are pandas DataFrames with Categorical dtypes, LightGBM can use them.
    # For explicit control, one might pass categorical_feature=['cat_col1', 'cat_col2'] to lgb.Dataset or lgb.train
    # Here, we assume data is already preprocessed with categorical columns as 'category' dtype.

    lgb_train = lgb.Dataset(X_train, label=y_train)  # , categorical_feature='auto')
    callbacks = []
    if verbose_eval is not None and verbose_eval > 0:
        callbacks.append(lgb.log_evaluation(period=verbose_eval))

    if X_valid is not None and y_valid is not None:
        lgb_valid = lgb.Dataset(
            X_valid, label=y_valid, reference=lgb_train
        )  # , categorical_feature='auto')
        evals_result = {}
        if early_stopping_rounds > 0:
            callbacks.append(
                lgb.early_stopping(
                    stopping_rounds=early_stopping_rounds,
                    verbose=verbose_eval > 0 if verbose_eval is not None else False,
                )
            )

        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=num_boost_round,
            valid_sets=[lgb_train, lgb_valid],
            valid_names=["train", "valid"],
            callbacks=callbacks,
            init_model=pretrained_model,
            # evals_result=evals_result # Not directly used here but good for inspection
        )
        # Store best_iteration if early stopping was used
        if model.best_iteration:
            print(f"LightGBM best iteration: {model.best_iteration}")
    else:
        # No validation set: train on all data, no early stopping
        # Early stopping callback is not used here.
        # We remove early_stopping from callbacks if it was added.
        callbacks = [
            cb
            for cb in callbacks
            if not isinstance(cb, lgb.callback._EarlyStoppingCallback)
        ]

        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=num_boost_round,
            callbacks=callbacks,
            init_model=pretrained_model,
        )
    return model


def tune_hyperparameters_lightgbm(
    X_train_full,
    y_train_full,
    param_grid,
    default_params=None,
    num_boost_round=1000,
    early_stopping_rounds=50,
    min_valid_folds=2,
    handle_zero_range="skip",
    cv_strategy="adaptive",
    n_splits=5,
    test_size=None,
):
    """
    Performs hyperparameter tuning for LightGBM with intelligent CV split handling.

    Args:
        X_train_full (pd.DataFrame): Full training feature set, sorted by time.
        y_train_full (pd.Series): Full training target set, sorted by time.
        param_grid (dict): Dictionary of hyperparameters to tune.
        default_params (dict): Default LightGBM parameters.
        num_boost_round (int): Maximum number of boosting rounds.
        early_stopping_rounds (int): Early stopping rounds.
        min_valid_folds (int): Minimum valid folds required.
        handle_zero_range (str): How to handle zero-range validation sets.
        cv_strategy (str): CV strategy - 'adaptive', 'stratified', or 'standard'
        n_splits (int): Number of CV splits
        test_size (int): Size of validation set (None for auto)

    Returns:
        tuple: (best_params, results_df)
    """
    if default_params is None:
        default_params = {}
    if "objective" not in default_params:
        default_params["objective"] = "regression"
    if "metric" not in default_params:
        default_params["metric"] = (
            "rmse"  # LightGBM often uses 'l2' or 'rmse' for regression
        )
    if "random_state" not in default_params:  # for reproducibility
        default_params["random_state"] = 42
    if (
        "n_estimators" in default_params
    ):  # n_estimators is an alias for num_boost_round in scikit-learn API
        # but in lgb.train it's num_boost_round. Ensure consistency or remove if causing conflict.
        # For lgb.train, num_boost_round is a direct parameter, not in 'params' dict.
        pass

    results = []
    best_avg_nrmse = float("inf")
    best_params_combo = None

    grid = ParameterGrid(param_grid)
    num_combinations = len(list(grid))
    print(
        f"Starting LightGBM hyperparameter tuning with {num_combinations} combinations using {cv_strategy} CV..."
    )
    X_train_full = X_train_full.sort_index()
    y_train_full = y_train_full.sort_index()

    if cv_strategy == "adaptive":
        cv_splits = create_adaptive_cv_splits(
            X_train_full, y_train_full, n_splits, test_size
        )
    elif cv_strategy == "stratified":
        cv_splits = create_stratified_temporal_splits(
            X_train_full, y_train_full, n_splits, test_size
        )
    elif cv_strategy == "standard":
        if test_size is None:
            tscv = TimeSeriesSplit(n_splits=n_splits)
        else:
            tscv = TimeSeriesSplit(n_splits=n_splits, test_size=test_size)
        cv_splits = [
            (train_idx, valid_idx) for train_idx, valid_idx in tscv.split(X_train_full)
        ]
    else:
        raise ValueError(f"Unknown cv_strategy: {cv_strategy}")

    print(f"Using {len(cv_splits)} CV splits for evaluation")

    for i, params_to_tune in enumerate(grid):
        current_lgb_params = default_params.copy()
        current_lgb_params.update(params_to_tune)
        # LightGBM's train API can be verbose, set verbosity if not specified
        if "verbosity" not in current_lgb_params:
            current_lgb_params[
                "verbosity"
            ] = -1  # Suppress lgb info messages unless verbose_eval is on

        fold_nrmse_scores = []
        valid_folds = 0
        skipped_folds = []

        print(f"\nTuning combination {i + 1}/{num_combinations}: {params_to_tune}")

        for fold, (train_idx, valid_idx) in enumerate(cv_splits):
            X_train, X_valid = (
                X_train_full.iloc[train_idx],
                X_train_full.iloc[valid_idx],
            )
            y_train, y_valid = (
                y_train_full.iloc[train_idx],
                y_train_full.iloc[valid_idx],
            )

            if (
                cv_strategy == "standard"
            ):  # For adaptive/stratified, validation is pre-checked
                fold_validation = validate_fold_quality(y_valid)
                if not fold_validation["is_valid"]:
                    print(f"  Fold {fold + 1}: SKIPPED - {fold_validation['reason']}")
                    skipped_folds.append((fold + 1, fold_validation["reason"]))
                    continue

            # Ensure categorical features are handled if X_train has them.
            # If X_train dtypes are already 'category', lgb.Dataset should handle it.
            # Example: cat_features = [col for col in X_train.columns if X_train[col].dtype == 'category']
            # if cat_features: current_lgb_params['categorical_feature'] = cat_features
            # However, lgb.Dataset(data, label, categorical_feature='auto') is often sufficient.

            print(
                f"  Fold {fold + 1}: Training with {len(X_train)} samples, Validating with {len(X_valid)} samples."
            )
            print(
                f"    Validation target range: [{y_valid.min():.2f}, {y_valid.max():.2f}], variance: {y_valid.var():.2f}"
            )

            try:
                model = train_lightgbm_model_fold(
                    X_train,
                    y_train,
                    X_valid,
                    y_valid,
                    params=current_lgb_params,
                    num_boost_round=num_boost_round,
                    early_stopping_rounds=early_stopping_rounds,
                    verbose_eval=0,  # Suppress per-fold training verbosity during tuning
                )

                # Ensure using best_iteration for prediction if early stopping was active
                best_iter = (
                    model.best_iteration if model.best_iteration else num_boost_round
                )
                y_pred_valid = model.predict(X_valid, num_iteration=best_iter)

                fold_nrmse = nrmse(
                    y_valid, y_pred_valid, handle_zero_range=handle_zero_range
                )

                if fold_nrmse is None:
                    print(
                        f"  Fold {fold + 1}: SKIPPED - Zero range in validation targets"
                    )
                    skipped_folds.append(
                        (fold + 1, "Zero range handled by nrmse function")
                    )
                    continue
                elif fold_nrmse == float("inf") or np.isnan(fold_nrmse):
                    print(
                        f"  Fold {fold + 1}: WARNING - Invalid NRMSE ({fold_nrmse}), skipping fold"
                    )
                    skipped_folds.append((fold + 1, f"Invalid NRMSE: {fold_nrmse}"))
                    continue

                fold_nrmse_scores.append(fold_nrmse)
                valid_folds += 1
                print(f"  Fold {fold + 1} NRMSE: {fold_nrmse:.4f}")

            except Exception as e:
                print(f"  Fold {fold + 1}: ERROR - {str(e)}")
                import traceback

                traceback.print_exc()  # Print stack trace for debugging
                skipped_folds.append((fold + 1, f"Training error: {str(e)}"))
                continue

        if valid_folds < min_valid_folds:
            print(
                f"  WARNING: Only {valid_folds} valid folds (minimum required: {min_valid_folds})"
            )
            print(f"  Skipped folds: {skipped_folds}")
            avg_fold_nrmse = float("inf")
            std_fold_nrmse = float("inf")
        else:
            avg_fold_nrmse = np.mean(fold_nrmse_scores)
            std_fold_nrmse = np.std(fold_nrmse_scores)

        print(
            f"Combination {params_to_tune} - Valid folds: {valid_folds}, Avg NRMSE: {avg_fold_nrmse:.4f} ± {std_fold_nrmse:.4f}"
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
            }
        )

        if avg_fold_nrmse < best_avg_nrmse and valid_folds >= min_valid_folds:
            best_avg_nrmse = avg_fold_nrmse
            best_params_combo = params_to_tune
            print(
                f"New best LightGBM parameters found: {best_params_combo} with Avg NRMSE: {best_avg_nrmse:.4f}"
            )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="avg_nrmse", ascending=True)

    print(f"\nLightGBM Hyperparameter tuning finished using {cv_strategy} CV strategy.")
    if best_params_combo:
        print(f"Best LightGBM parameters: {best_params_combo}")
        print(f"Best Average NRMSE: {best_avg_nrmse:.4f}")
    else:
        print(
            "No successful LightGBM parameter combination found or insufficient valid folds."
        )

    return best_params_combo, results_df


if __name__ == "__main__":
    print("--- Testing modeling.py ---")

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

    print(
        f"Dummy X_train_full shape: {X_dummy_train_full.shape}, Dtypes: \n{X_dummy_train_full.dtypes}"
    )
    print(f"Dummy y_train_full shape: {y_dummy_train_full.shape}")
    print(f"X_train_full has NaNs: {X_dummy_train_full.isnull().sum().sum()}")
    print(f"y_train_full has NaNs: {y_dummy_train_full.isnull().sum()}")

    # Test single fold training
    print("\n--- Testing single fold training ---")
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

    # Using a small number of splits and smaller test_size for faster testing
    # Test size for TimeSeriesSplit means number of samples in the test set for each split
    # Ensure test_size is reasonable, e.g., a few days or weeks of hourly data
    val_days = 7  # 7 days for validation
    hourly_val_samples = val_days * 24

    print("\n--- Testing LightGBM single fold training ---")
    fixed_lgbm_params = {
        "objective": "regression",
        "metric": "rmse",
        "random_state": 42,
        "n_jobs": -1,  # Use all available cores
        "verbosity": -1,  # Suppress default LightGBM info
    }
    single_fold_lgbm_params = {
        **fixed_lgbm_params,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "max_depth": -1,  # No limit for LightGBM by default, often preferred
    }

    try:
        model_lgbm_fold_test = train_lightgbm_model_fold(
            X_train_fold_test,
            y_train_fold_test,
            X_valid_fold_test,
            y_valid_fold_test,
            params=single_fold_lgbm_params,
            num_boost_round=100,
            early_stopping_rounds=10,
            verbose_eval=20,
        )
        print("LightGBM single fold training successful.")
        # LightGBM model object doesn't directly store best_score in the same way as XGBoost's Booster
        # We can get it from evals_result if captured, or re-evaluate on validation set
        # For simplicity, we'll just note completion and best iteration here.
        print(f"LightGBM model best iteration: {model_lgbm_fold_test.best_iteration}")

        preds_lgbm = model_lgbm_fold_test.predict(
            X_valid_fold_test, num_iteration=model_lgbm_fold_test.best_iteration
        )
        fold_nrmse_lgbm_test = nrmse(y_valid_fold_test, preds_lgbm)
        print(f"NRMSE on validation set for LightGBM fold: {fold_nrmse_lgbm_test:.4f}")

    except Exception as e:
        print(f"Error in LightGBM single fold training test: {e}")
        import traceback

        traceback.print_exc()

    print("\n--- Testing LightGBM hyperparameter tuning ---")
    param_grid_lgbm_test = {
        "num_leaves": [20, 31],  # Example: smaller num_leaves
        "learning_rate": [0.1, 0.05],
        "feature_fraction": [0.8, 0.9],  # Equivalent to colsample_bytree in XGBoost
    }

    # Using the same tscv_test for LightGBM as for XGBoost for consistency in this test script
    try:
        best_lgbm_params_found, tuning_lgbm_results_df = tune_hyperparameters_lightgbm(
            X_dummy_train_full,
            y_dummy_train_full,
            param_grid_lgbm_test,
            default_params=fixed_lgbm_params,
            num_boost_round=50,
            early_stopping_rounds=5,
            # cv_strategy, n_splits, test_size will use defaults or can be specified
            # For this test, let's use the 'standard' TimeSeriesSplit defined as tscv_test earlier
            # To do this, we need to modify tune_hyperparameters_lightgbm to accept cv_splits directly
            # or rely on its internal creation. For now, let's test with 'adaptive' (default).
            cv_strategy="adaptive",  # Or 'standard' if we pass tscv_test as an argument if supported
            n_splits=2,  # Keep it small for testing
            test_size=hourly_val_samples,  # Defined earlier
        )
        print("\nLightGBM Hyperparameter tuning test successful.")
        if best_lgbm_params_found:
            print(f"Best LightGBM parameters found: {best_lgbm_params_found}")
        print("LightGBM Tuning results table (top 5):")
        print(tuning_lgbm_results_df.head())
    except Exception as e:
        print(f"Error in LightGBM hyperparameter tuning test: {e}")
        import traceback

        traceback.print_exc()
