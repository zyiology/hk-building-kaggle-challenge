import logging
from typing import Any, Callable, Dict, List, Optional, Tuple, cast

import matplotlib.pyplot as plt
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
import xgboost.callback
from catboost import CatBoostRegressor, Pool
from sklearn.model_selection import ParameterGrid, TimeSeriesSplit
from src.config import Config
from src.ensemble.diagnostics import plot_residuals

from src.modeling import (
    create_adaptive_cv_splits,
    create_stratified_temporal_splits,
    create_grouped_temporal_splits,
    nrmse,
    validate_fold_quality,
)

logger = logging.getLogger(__name__)


def train_model_cv(
    X_train_full: pd.DataFrame,
    y_train_full: pd.Series,
    model_type: str,
    params: Dict[str, Any],
    num_boost_round: int = 1000,
    early_stopping_rounds: int = 50,
    cv_strategy: str = "grouped",
    n_splits: int = 5,
    test_size: Optional[int] = None,
    plot_oof: bool = False,
    run_diagnostics: bool = False,
) -> Tuple[pd.Series, List[xgb.Booster] | List[lgb.Booster] | List[CatBoostRegressor]]:
    """
    Trains a model using cross-validation to generate out-of-fold (OOF) predictions.

    This function trains a model on several folds of the data. For each fold,
    it predicts on the validation set. These validation predictions are collected
    to form a complete set of OOF predictions for the entire training dataset.
    The models trained on each fold are also returned.

    Args:
        X_train_full: The complete training feature dataset.
        y_train_full: The complete training target variable.
        model_type: The type of model to train ('xgboost', 'lightgbm', 'catboost').
        params: The hyperparameters for the model.
        num_boost_round: The maximum number of boosting rounds.
        early_stopping_rounds: The number of rounds for early stopping.
        cv_strategy: The cross-validation strategy to use ('adaptive', 'stratified', 'standard').
        n_splits: The number of folds for cross-validation.
        test_size: The size of the test set in each fold (for 'standard' CV).
        plot_oof: Whether to plot OOF predictions against actuals.
        run_diagnostics: Whether to run and plot diagnostic analyses (e.g., residuals).

    Returns:
        A tuple containing:
        - oof_preds (pd.Series): The out-of-fold predictions, indexed same as y_train_full.
        - models (List[Any]): A list of the models trained on each fold.
    """
    logger.info(
        f"Starting CV training for {model_type.upper()} to generate OOF predictions..."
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
    elif cv_strategy == "grouped":
        cv_splits = create_grouped_temporal_splits(
            X_train_full,
            y_train_full,
            group_col=Config.BUILDING_ID_COL,
            n_splits=n_splits,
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

    oof_preds = pd.Series(
        np.nan, index=X_train_full.index, dtype=float, name="oof_preds"
    )
    models = []
    y_true_collected = []
    y_pred_collected = []
    building_id_collected = []

    for fold, (train_idx, valid_idx) in enumerate(cv_splits):
        X_train, X_valid = X_train_full.iloc[train_idx], X_train_full.iloc[valid_idx]
        y_train, y_valid = y_train_full.iloc[train_idx], y_train_full.iloc[valid_idx]

        logger.info(f"--- Fold {fold + 1}/{len(cv_splits)} ---")
        logger.info(
            f"Train period: {X_train.index.min()} to {X_train.index.max()} ({len(X_train)} samples)"
        )
        logger.info(
            f"Valid period: {X_valid.index.min()} to {X_valid.index.max()} ({len(X_valid)} samples)"
        )

        fold_model = train_model_fold(
            X_train,
            y_train,
            X_valid,
            y_valid,
            model_type=model_type,
            params=params,
            num_boost_round=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
            verbose_eval=250,
        )

        # Get best iteration if applicable
        best_iteration = get_best_iteration(
            fold_model, early_stopping_rounds, num_boost_round
        )

        # Make predictions on validation set
        if isinstance(fold_model, xgb.Booster):
            dvalid = xgb.DMatrix(X_valid, enable_categorical=True)
            fold_preds = fold_model.predict(dvalid, iteration_range=(0, best_iteration))
        elif isinstance(fold_model, lgb.Booster):
            fold_preds = fold_model.predict(X_valid, num_iteration=best_iteration)
        elif isinstance(fold_model, CatBoostRegressor):
            fold_preds = fold_model.predict(X_valid)
        else:
            raise ValueError(f"Unsupported model_type: {model_type}")

        oof_preds.iloc[valid_idx] = fold_preds  # type: ignore
        models.append(fold_model)

        # Collect true values and predictions for final score calculation
        y_true_collected.append(y_valid)
        y_pred_collected.append(
            # TODO see if can figure out why type checker complains about this
            pd.Series(data=fold_preds, index=y_valid.index, name=Config.TARGET_COL)  # type: ignore
        )
        building_id_collected.append(X_valid[Config.BUILDING_ID_COL])

        score = nrmse(y_valid, fold_preds)
        logger.info(f"Fold {fold + 1} NRMSE: {score:.4f}")

    # Final score
    # Validate collected lists are all pd.Series
    for lst, name in [
        (y_true_collected, "y_true_collected"),
        (y_pred_collected, "y_pred_collected"),
        (building_id_collected, "building_id_collected"),
    ]:
        for idx, obj in enumerate(lst):
            if not isinstance(obj, pd.Series):
                raise TypeError(f"Expected pd.Series in {name}[{idx}], got {type(obj)}")

    # Concatenate lists of Series and cast to pd.Series for static type consistency
    y_true_final = cast(pd.Series, pd.concat(y_true_collected))
    y_pred_final = cast(pd.Series, pd.concat(y_pred_collected))
    building_id_final = cast(pd.Series, pd.concat(building_id_collected))
    overall_nrmse = nrmse(y_true_final, y_pred_final)
    logger.info(f"Overall OOF NRMSE: {overall_nrmse:.4f}")

    if run_diagnostics:
        logger.info(f"Running diagnostics for {model_type}...")
        plot_residuals(
            y_true_final,
            y_pred_final,
            model_type,
            X_train_full,
            building_ids=building_id_final,
        )

    if plot_oof:
        logger.info("Plotting OOF predictions against actuals...")
        results_df = pd.DataFrame({"y_true": y_train_full, "oof_preds": oof_preds})
        results_df = pd.concat(
            [results_df, X_train_full[[Config.BUILDING_ID_COL]]], axis=1
        )

        unique_buildings = results_df[Config.BUILDING_ID_COL].unique()

        for building in unique_buildings:
            building_df = results_df[results_df[Config.BUILDING_ID_COL] == building]

            plt.figure(figsize=(18, 6))
            plt.plot(
                building_df.index,
                building_df["y_true"],
                label="Actual Values",
                alpha=0.8,
            )
            plt.plot(
                building_df.index,
                building_df["oof_preds"],
                label="OOF Predictions",
                linestyle="--",
                alpha=0.7,
            )
            plt.title(f"OOF Predictions vs. Actuals for Building: {building}")
            plt.xlabel("Timestamp")
            plt.ylabel("Cooling Load")
            plt.legend()
            plt.grid(True, which="both", linestyle="--", linewidth=0.5)
            plt.tight_layout()
            plt.savefig(
                Config.ENSEMBLE_RESULTS_DIR
                / "figures"
                / f"oof_preds_{building}_{model_type}.png"
            )
            plt.close()

    return oof_preds, models


def get_best_iteration(
    model: Any, early_stopping_rounds: Optional[int], num_boost_round: int
) -> int:
    """Gets the best iteration from a trained model."""
    if not early_stopping_rounds:
        return num_boost_round

    if isinstance(model, CatBoostRegressor):
        return model.get_best_iteration() or num_boost_round
    elif hasattr(model, "best_iteration") and model.best_iteration is not None:
        # For XGBoost and LightGBM
        return model.best_iteration
    return num_boost_round


def train_model_fold(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_valid: Optional[pd.DataFrame] = None,
    y_valid: Optional[pd.Series] = None,
    model_type: str = "xgboost",
    params: Dict[str, Any] = {},
    num_boost_round: int = 1000,
    early_stopping_rounds: Optional[int] = 50,
    verbose_eval: int = 100,
    existing_model: Optional[Any] = None,
) -> Any:
    """
    Trains a model (XGBoost, LightGBM, or CatBoost) for a single fold.
    """
    # --- XGBoost ---
    if model_type == "xgboost":
        dtrain = xgb.DMatrix(X_train, label=y_train, enable_categorical=True)
        evals = []
        if X_valid is not None:
            dvalid = xgb.DMatrix(X_valid, label=y_valid, enable_categorical=True)
            evals = [(dtrain, "train"), (dvalid, "valid")]

        xgb_callbacks = []
        if early_stopping_rounds and X_valid is not None:
            early_stop = xgboost.callback.EarlyStopping(rounds=early_stopping_rounds)
            xgb_callbacks.append(early_stop)

        model = xgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            evals=evals,
            callbacks=xgb_callbacks,
            verbose_eval=verbose_eval,
            xgb_model=existing_model,
        )
        return model

    # --- LightGBM ---
    elif model_type == "lightgbm":
        # Ensure categorical features are handled correctly
        categorical_features = list(X_train.select_dtypes(include="category").columns)
        if not categorical_features:
            categorical_features = "auto"

        dtrain = lgb.Dataset(
            X_train,
            label=y_train,
            categorical_feature=categorical_features,
            free_raw_data=False,
        )
        evals = []
        callbacks: list[Callable] = [lgb.log_evaluation(period=verbose_eval)]
        if X_valid is not None:
            dvalid = lgb.Dataset(
                X_valid,
                label=y_valid,
                reference=dtrain,
                categorical_feature=categorical_features,
                free_raw_data=False,
            )
            evals.append(dvalid)
            if early_stopping_rounds:
                callbacks.append(
                    lgb.early_stopping(
                        early_stopping_rounds, verbose=True, min_delta=1e-5
                    )
                )

        model = lgb.train(
            params,
            dtrain,
            num_boost_round=num_boost_round,
            valid_sets=evals,
            valid_names=["train", "valid"] if X_valid is not None else ["train"],
            callbacks=callbacks,
            init_model=existing_model,
        )
        return model

    # --- CatBoost ---
    elif model_type == "catboost":
        cat_features = list(X_train.select_dtypes(include="category").columns)
        train_pool = Pool(data=X_train, label=y_train, cat_features=cat_features)
        eval_pool = None
        if X_valid is not None:
            eval_pool = Pool(data=X_valid, label=y_valid, cat_features=cat_features)

        model = CatBoostRegressor(
            iterations=num_boost_round,
            early_stopping_rounds=early_stopping_rounds,
            **params,
        )

        model.fit(
            train_pool,
            eval_set=eval_pool,
            verbose=verbose_eval,
            init_model=existing_model,
        )
        return model

    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


def tune_hyperparameters(
    X_train_full,
    y_train_full,
    model_type,
    param_grid,
    default_params=None,
    num_boost_round=2000,
    early_stopping_rounds=50,
    min_valid_folds=2,
    handle_zero_range="skip",
    cv_strategy="adaptive",
    n_splits=5,
    test_size=None,
    existing_model=None,
):
    """
    Performs hyperparameter tuning for XGBoost, LightGBM, or CatBoost.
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
        f"Starting hyperparameter tuning for {model_type.upper()} with {num_combinations} combinations using {cv_strategy} CV..."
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
    elif cv_strategy == "grouped":
        cv_splits = create_grouped_temporal_splits(
            X_train_full,
            y_train_full,
            group_col=Config.BUILDING_ID_COL,
            n_splits=n_splits,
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

    logger.info(f"Using {len(cv_splits)} CV splits for evaluation")

    for i, params_to_tune in enumerate(grid):
        current_params = default_params.copy()
        current_params.update(params_to_tune)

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

            try:
                model = train_model_fold(
                    X_train,
                    y_train,
                    X_valid,
                    y_valid,
                    model_type=model_type,
                    params=current_params,
                    num_boost_round=num_boost_round,
                    early_stopping_rounds=early_stopping_rounds,
                    verbose_eval=False,
                    existing_model=existing_model,
                )

                # Get best iteration and make predictions
                best_iter = get_best_iteration(
                    model, early_stopping_rounds, num_boost_round
                )
                if isinstance(model, xgb.Booster):
                    dvalid_pred = xgb.DMatrix(X_valid, enable_categorical=True)
                    y_pred_valid = model.predict(
                        dvalid_pred, iteration_range=(0, best_iter)
                    )
                elif isinstance(model, lgb.Booster):
                    y_pred_valid = model.predict(X_valid, num_iteration=best_iter)
                elif isinstance(model, CatBoostRegressor):
                    y_pred_valid = model.predict(X_valid)
                else:
                    raise ValueError(f"Unsupported model_type: {model_type}")

                fold_best_iterations.append(best_iter)
                fold_nrmse = nrmse(
                    y_valid, y_pred_valid, handle_zero_range=handle_zero_range
                )

                if fold_nrmse is None or fold_nrmse == float("inf"):
                    reason = (
                        "Zero range in validation targets"
                        if fold_nrmse is None
                        else "Infinite NRMSE"
                    )
                    logger.info(f"  Fold {fold + 1}: SKIPPED - {reason}")
                    skipped_folds.append((fold + 1, reason))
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

    logger.info(f"\nHyperparameter tuning finished for {model_type.upper()}.")
    if best_params_combo:
        logger.info(f"Best parameters: {best_params_combo}")
        logger.info(f"Best Average NRMSE: {best_avg_nrmse:.4f}")
        logger.info(f"Best number of boosting rounds: {best_num_boost_round}")
    else:
        logger.info("No successful parameter combination found.")

    return best_params_combo, results_df, best_num_boost_round


def tune_and_train(
    X_train,
    y_train,
    model_type,
    param_grid,
    default_params,
    run_hyperparameter_tuning,
    num_boost_round_default=1000,
    existing_model=None,
    cv_strategy="adaptive",
    n_splits=5,
    test_size=None,
):
    """
    Helper function to optionally tune hyperparameters and then train a model.
    """
    final_params = default_params.copy()
    num_boost_round = num_boost_round_default

    if run_hyperparameter_tuning:
        logger.info(
            f"Running cross-validation and hyperparameter tuning for {model_type}..."
        )
        tuned_params, _, best_rounds = tune_hyperparameters(
            X_train,
            y_train,
            model_type=model_type,
            param_grid=param_grid,
            default_params=default_params.copy(),
            cv_strategy=cv_strategy,
            n_splits=n_splits,
            test_size=test_size,
            existing_model=existing_model,
            num_boost_round=num_boost_round_default,
        )
        if tuned_params:
            final_params.update(tuned_params)
            num_boost_round = best_rounds
        logger.info(f"Best hyperparameters after tuning: {final_params}")
        logger.info(f"Optimal boosting rounds: {num_boost_round}")
    else:
        logger.info("Skipping hyperparameter tuning, using default parameters.")

    logger.info(f"Training final {model_type} model...")
    model = train_model_fold(
        X_train,
        y_train,
        X_valid=None,
        y_valid=None,
        model_type=model_type,
        params=final_params,
        num_boost_round=num_boost_round,
        early_stopping_rounds=None,  # No early stopping on final train
        verbose_eval=100,
        existing_model=existing_model,
    )
    return model, final_params, num_boost_round
