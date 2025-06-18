import numpy as np
import pandas as pd
import xgboost as xgb
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit, ParameterGrid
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
    if 'objective' not in params:
        params['objective'] = 'regression' # Default for regression
    if 'metric' not in params:
        params['metric'] = 'rmse' # Default metric

    # LightGBM recommends converting categorical features to int or using pandas Categorical type.
    # If X_train and X_valid are pandas DataFrames with Categorical dtypes, LightGBM can use them.
    # For explicit control, one might pass categorical_feature=['cat_col1', 'cat_col2'] to lgb.Dataset or lgb.train
    # Here, we assume data is already preprocessed with categorical columns as 'category' dtype.

    lgb_train = lgb.Dataset(X_train, label=y_train) #, categorical_feature='auto')
    callbacks = []
    if verbose_eval is not None and verbose_eval > 0:
        callbacks.append(lgb.log_evaluation(period=verbose_eval))

    if X_valid is not None and y_valid is not None:
        lgb_valid = lgb.Dataset(X_valid, label=y_valid, reference=lgb_train) #, categorical_feature='auto')
        evals_result = {}
        if early_stopping_rounds > 0:
            callbacks.append(lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=verbose_eval > 0 if verbose_eval is not None else False))

        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=num_boost_round,
            valid_sets=[lgb_train, lgb_valid],
            valid_names=['train', 'valid'],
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
        callbacks = [cb for cb in callbacks if not isinstance(cb, lgb.callback.EarlyStoppingCallback)]

        model = lgb.train(
            params,
            lgb_train,
            num_boost_round=num_boost_round,
            callbacks=callbacks,
            init_model=pretrained_model,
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
    cv_strategy="adaptive",  # New parameter
    n_splits=5,  # New parameter
    test_size=None,  # New parameter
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
        cv_strategy (str): CV strategy - 'adaptive', 'stratified', or 'standard'
        n_splits (int): Number of CV splits
        test_size (int): Size of validation set (None for auto)

    Returns:
        tuple: (best_params, results_df)
    """
    if default_params is None:
        default_params = {}

    results = []
    best_avg_nrmse = float("inf")
    best_params_combo = None

    grid = ParameterGrid(param_grid)
    num_combinations = len(list(grid))
    print(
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
        print(f"Using provided cv_splitter with {len(cv_splits)} splits")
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

    print(f"Using {len(cv_splits)} CV splits for evaluation")

    for i, params_to_tune in enumerate(grid):
        current_xgb_params = default_params.copy()
        current_xgb_params.update(params_to_tune)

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

            # For adaptive/stratified, validation should already be done, but double-check
            if cv_strategy == "standard":
                fold_validation = validate_fold_quality(y_valid)
                if not fold_validation["is_valid"]:
                    print(f"  Fold {fold + 1}: SKIPPED - {fold_validation['reason']}")
                    skipped_folds.append((fold + 1, fold_validation["reason"]))
                    continue

            print(
                f"  Fold {fold + 1}: Training with {len(X_train)} samples, Validating with {len(X_valid)} samples."
            )
            print(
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
                )

                dvalid_pred = xgb.DMatrix(X_valid, enable_categorical=True)
                y_pred_valid = model.predict(
                    dvalid_pred, iteration_range=(0, model.best_iteration)
                )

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
                elif fold_nrmse == float("inf"):
                    print(f"  Fold {fold + 1}: WARNING - Infinite NRMSE, skipping fold")
                    skipped_folds.append((fold + 1, "Infinite NRMSE"))
                    continue

                fold_nrmse_scores.append(fold_nrmse)
                valid_folds += 1
                print(f"  Fold {fold + 1} NRMSE: {fold_nrmse:.4f}")

            except Exception as e:
                print(f"  Fold {fold + 1}: ERROR - {str(e)}")
                skipped_folds.append((fold + 1, f"Training error: {str(e)}"))
                continue

        # Evaluate parameter combination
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
                f"New best parameters found: {best_params_combo} with Avg NRMSE: {best_avg_nrmse:.4f}"
            )

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values(by="avg_nrmse", ascending=True)

    print(f"\nHyperparameter tuning finished using {cv_strategy} CV strategy.")
    if best_params_combo:
        print(f"Best parameters: {best_params_combo}")
        print(f"Best Average NRMSE: {best_avg_nrmse:.4f}")
    else:
        print("No successful parameter combination found or insufficient valid folds.")

    return best_params_combo, results_df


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
    if 'objective' not in default_params:
        default_params['objective'] = 'regression'
    if 'metric' not in default_params:
        default_params['metric'] = 'rmse' # LightGBM often uses 'l2' or 'rmse' for regression
    if 'random_state' not in default_params: # for reproducibility
        default_params['random_state'] = 42
    if 'n_estimators' in default_params: # n_estimators is an alias for num_boost_round in scikit-learn API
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
        if 'verbosity' not in current_lgb_params:
             current_lgb_params['verbosity'] = -1 # Suppress lgb info messages unless verbose_eval is on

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

            if cv_strategy == "standard": # For adaptive/stratified, validation is pre-checked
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
                    verbose_eval=0, # Suppress per-fold training verbosity during tuning
                )

                # Ensure using best_iteration for prediction if early stopping was active
                best_iter = model.best_iteration if model.best_iteration else num_boost_round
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
                    print(f"  Fold {fold + 1}: WARNING - Invalid NRMSE ({fold_nrmse}), skipping fold")
                    skipped_folds.append((fold + 1, f"Invalid NRMSE: {fold_nrmse}"))
                    continue

                fold_nrmse_scores.append(fold_nrmse)
                valid_folds += 1
                print(f"  Fold {fold + 1} NRMSE: {fold_nrmse:.4f}")

            except Exception as e:
                print(f"  Fold {fold + 1}: ERROR - {str(e)}")
                import traceback
                traceback.print_exc() # Print stack trace for debugging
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
        print("No successful LightGBM parameter combination found or insufficient valid folds.")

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
        print("Single fold training successful.")
        print(
            f"Model best iteration: {model_fold_test.best_iteration}, Best RMSE on validation: {model_fold_test.best_score}"
        )

        dvalid_test_pred = xgb.DMatrix(X_valid_fold_test, enable_categorical=True)
        preds = model_fold_test.predict(
            dvalid_test_pred, iteration_range=(0, model_fold_test.best_iteration)
        )
        fold_nrmse_test = nrmse(y_valid_fold_test, preds)
        print(f"NRMSE on validation set for this fold: {fold_nrmse_test:.4f}")

    except Exception as e:
        print(f"Error in single fold training test: {e}")
        import traceback

        traceback.print_exc()

    # Test hyperparameter tuning
    print("\n--- Testing hyperparameter tuning ---")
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
    # print(f"Tuning with {len(X_dummy_tune)} samples for test.")
    # Using full dummy data for this test, as it's not excessively large

    try:
        best_params_found, tuning_results_df = tune_hyperparameters_xgboost(
            X_dummy_train_full,
            y_dummy_train_full,
            param_grid_test,
            tscv_test, # This uses the old cv_splitter argument style
            default_params=fixed_xgb_params,  # Pass the fixed parameters
            num_boost_round=50,  # Max rounds for tuning trials (shorter for test)
            early_stopping_rounds=5,  # Early stopping for tuning trials (shorter for test)
        )
        print("\nHyperparameter tuning test successful.")
        if best_params_found:
            print(f"Best parameters found: {best_params_found}")
        print("Tuning results table (top 5):")
        print(tuning_results_df.head())
    except Exception as e:
        print(f"Error in hyperparameter tuning test: {e}")
        import traceback
        traceback.print_exc()

    print("\n--- Testing LightGBM single fold training ---")
    fixed_lgbm_params = {
        "objective": "regression",
        "metric": "rmse",
        "random_state": 42,
        "n_jobs": -1, # Use all available cores
        "verbosity": -1, # Suppress default LightGBM info
    }
    single_fold_lgbm_params = {
        **fixed_lgbm_params,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "max_depth": -1, # No limit for LightGBM by default, often preferred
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

        preds_lgbm = model_lgbm_fold_test.predict(X_valid_fold_test, num_iteration=model_lgbm_fold_test.best_iteration)
        fold_nrmse_lgbm_test = nrmse(y_valid_fold_test, preds_lgbm)
        print(f"NRMSE on validation set for LightGBM fold: {fold_nrmse_lgbm_test:.4f}")

    except Exception as e:
        print(f"Error in LightGBM single fold training test: {e}")
        import traceback
        traceback.print_exc()


    print("\n--- Testing LightGBM hyperparameter tuning ---")
    param_grid_lgbm_test = {
        "num_leaves": [20, 31], # Example: smaller num_leaves
        "learning_rate": [0.1, 0.05],
        "feature_fraction": [0.8, 0.9], # Equivalent to colsample_bytree in XGBoost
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
            cv_strategy="adaptive", # Or 'standard' if we pass tscv_test as an argument if supported
            n_splits=2, # Keep it small for testing
            test_size=hourly_val_samples # Defined earlier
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
