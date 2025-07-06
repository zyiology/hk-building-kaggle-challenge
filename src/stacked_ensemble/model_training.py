import logging
import pandas as pd
import matplotlib.pyplot as plt

# Corrected relative imports
from src.ensemble.train_model import tune_and_train, train_model_cv
from src.ensemble.ridge import train_ridge
from src.config import Config
from src.ensemble.diagnostics import (
    plot_feature_importance,
    analyze_shap_values,
    log_ridge_coefficients,
)
from .feature_engineering import get_feature_sets

import xgboost as xgb

logger = logging.getLogger(__name__)


def train_tree_models(
    X, y, feature_set, existing_models=None, quick_train=True, id="", stage=1
):
    """Train or fine-tune XGBoost, LightGBM, and CatBoost models for a specific stage."""
    logger.info(f"--- Training Stage {stage} Tree-Based Models (ID: {id}) ---")
    
    # Ensure all features in the set are actually in X's columns
    feature_set = [f for f in feature_set if f in X.columns]
    X_filtered = X[feature_set]

    # Define hyperparameter grids
    fast_grids = {
        "xgboost": {"max_depth": [6], "eta": [0.05]},
        "lightgbm": {"num_leaves": [60], "learning_rate": [0.05]},
        "catboost": {"depth": [6], "learning_rate": [0.05]},
    }
    # slow_grids = {
    #     "xgboost": {"max_depth": [6, 8], "eta": [0.02, 0.05]},
    #     "lightgbm": {"num_leaves": [40, 60], "learning_rate": [0.02, 0.05]},
    #     "catboost": {"depth": [6, 8], "learning_rate": [0.02, 0.05]},
    # }

    slow_grids = {
        "xgboost": {
            "max_depth": [6, 8, 10],
            "eta": [0.02, 0.05],
            "subsample": [0.7, 0.8],
            "colsample_bytree": [0.7, 0.8],
        },
        "lightgbm": {
            "num_leaves": [40, 60, 80],
            "learning_rate": [0.02, 0.05],
            "feature_fraction": [0.7, 0.8],
            "bagging_fraction": [0.7, 0.8],
        },
        "catboost": {
            "depth": [6, 8, 10],
            "learning_rate": [0.02, 0.05],
            "l2_leaf_reg": [1, 3],
            "subsample": [0.7, 0.8],
        },
    }

    param_grids = fast_grids if quick_train else slow_grids

    model_configs = {
        "xgboost": {
            "param_grid": param_grids["xgboost"],
            "default_params": {
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "seed": Config.RANDOM_SEED,
                "tree_method": "hist",
                "enable_categorical": True,
            },
            "num_boost_round_default": 1000,
        },
        "lightgbm": {
            "param_grid": param_grids["lightgbm"],
            "default_params": {
                "objective": "regression_l1",
                "metric": "rmse",
                "seed": Config.RANDOM_SEED,
                "n_jobs": -1,
                "verbose": -1,
            },
            "num_boost_round_default": 2000,
        },
        "catboost": {
            "param_grid": param_grids["catboost"],
            "default_params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "random_seed": Config.RANDOM_SEED,
                "verbose": 0,
                "allow_writing_files": False,
            },
            "num_boost_round_default": 2000,
        },
    }

    trained_models = {}
    X_sample = X_filtered.sample(
        n=min(2500, len(X_filtered)), random_state=Config.RANDOM_SEED
    )

    for name, config in model_configs.items():
        existing_model = None
        run_hyperparameter_tuning = True
        cv_strategy = "grouped"
        if existing_models and name in existing_models:
            logger.info(f"Fine-tuning {name} model for Stage {stage}...")
            existing_model, params, _ = existing_models[name]
            config["param_grid"] = {k: [v] for k, v in params.items()}
            run_hyperparameter_tuning = False
            cv_strategy = "timeseries"
        else:
            logger.info(f"Training {name} model from scratch for Stage {stage}...")

        model, final_params, best_rounds = tune_and_train(
            X_filtered,
            y,
            model_type=name,
            param_grid=config["param_grid"],
            default_params=config["default_params"],
            run_hyperparameter_tuning=run_hyperparameter_tuning,
            cv_strategy=cv_strategy,
            n_splits=5,
            num_boost_round_default=config["num_boost_round_default"],
            existing_model=existing_model,
        )
        trained_models[name] = (model, final_params, best_rounds)

        plot_feature_importance(
            model, f"{name}_stage{stage}", list(X_filtered.columns), id=id
        )
        analyze_shap_values(
            model, f"{name}_stage{stage}", X_sample, list(X_filtered.columns), id=id
        )

    return trained_models


def train_ridge_meta_model(X, y, tree_models, feature_set, id="", stage=1):
    """Train a Ridge regression model as a meta-learner for a specific stage."""
    logger.info(f"--- Training Stage {stage} Ridge Meta-Model (ID: {id}) ---")

    feature_set = [f for f in feature_set if f in X.columns]
    X_filtered = X[feature_set].sort_index()
    y_sorted = y.sort_index()

    oof_preds = {}
    for name, (model, params, best_rounds) in tree_models.items():
        preds, _ = train_model_cv(
            X_filtered,
            y_sorted,
            model_type=name,
            params=params,
            num_boost_round=best_rounds,
            early_stopping_rounds=50,
            cv_strategy="grouped" if y.name != "y_new" else "adaptive",
            n_splits=5,
        )
        oof_preds[name] = preds

    Xy_meta_train = pd.DataFrame(oof_preds, index=y_sorted.index)
    Xy_meta_train["y"] = y_sorted.to_numpy()
    Xy_meta_train[Config.BUILDING_ID_COL] = X[
        Config.BUILDING_ID_COL
    ].to_numpy()

    Xy_meta_train = Xy_meta_train.dropna()

    X_meta_train = Xy_meta_train.drop(columns=["y", Config.BUILDING_ID_COL])
    y_meta_train = Xy_meta_train["y"]

    ridge_model = train_ridge(
        X_meta_train, y_meta_train, {"fit_intercept": True}
    )
    log_ridge_coefficients(
        ridge_model, list(X_meta_train.columns), id=f"{id}_stage{stage}"
    )

    return ridge_model, Xy_meta_train


def train_stacked_ensemble(
    X,
    y,
    quick_train=True,
    id="",
    existing_models_stage1=None,
    existing_models_stage2=None,
):
    """
    Trains a two-stage stacked ensemble model.
    Stage 1: Time features -> Predicts primary load.
    Stage 2: Weather features -> Predicts residuals of Stage 1.
    """
    logger.info(f"===== Starting Two-Stage Ensemble Training for ID: {id} =====")
    
    # Dynamically get feature sets
    time_features, weather_features = get_feature_sets(X.columns.tolist())
    logger.info(f"Time features count: {len(time_features)}")
    logger.info(f"Weather features count: {len(weather_features)}")

    X_time = X[time_features]

    # --- Stage 1: Time Features ---
    tree_models_s1 = train_tree_models(
        X_time,
        y,
        time_features,
        existing_models=existing_models_stage1,
        quick_train=quick_train,
        id=id,
        stage=1,
    )
    ridge_model_s1, oof_preds_s1_df = train_ridge_meta_model(
        X, y, tree_models_s1, time_features, id=id, stage=1
    )

    # Calculate Stage 1 predictions on the full dataset to get residuals
    meta_features_s1 = oof_preds_s1_df.drop(columns=["y", Config.BUILDING_ID_COL])
    preds_s1 = ridge_model_s1.predict(meta_features_s1)
    residuals = oof_preds_s1_df["y"] - preds_s1
    residuals.name = "residuals"

    # --- Stage 2: Weather Features (predicting residuals) ---
    # Create a dataframe for alignment that contains the index, building_id, and residuals
    alignment_df = oof_preds_s1_df[[Config.BUILDING_ID_COL]].copy()
    alignment_df['residuals'] = residuals

    # Reset index on both X and the alignment df to use timestamp and building_id as merge keys
    X_reset = X.reset_index().rename(columns={'Date time': 'timestamp'})
    alignment_df_reset = alignment_df.reset_index().rename(columns={'Date time': 'timestamp'})

    # Ensure the merge keys have the same type to avoid issues
    X_reset[Config.BUILDING_ID_COL] = X_reset[Config.BUILDING_ID_COL].astype(str)
    alignment_df_reset[Config.BUILDING_ID_COL] = alignment_df_reset[Config.BUILDING_ID_COL].astype(str)
    
    # Merge to get the correctly aligned features for the residuals
    aligned_s2_data = pd.merge(
        X_reset,
        alignment_df_reset,
        on=['timestamp', Config.BUILDING_ID_COL]
    )

    # Set the timestamp back as the index for training
    aligned_s2_data = aligned_s2_data.set_index('timestamp')
    
    # Restore the categorical dtype for building_id after the merge
    aligned_s2_data[Config.BUILDING_ID_COL] = aligned_s2_data[Config.BUILDING_ID_COL].astype('category')

    # X_s2 contains the features for Stage 2, perfectly aligned with the residuals
    X_s2 = aligned_s2_data.drop(columns=['residuals'])
    y_s2 = aligned_s2_data['residuals']

    tree_models_s2 = train_tree_models(
        X_s2,
        y_s2,
        weather_features,
        existing_models=existing_models_stage2,
        quick_train=quick_train,
        id=id,
        stage=2,
    )
    ridge_model_s2, _ = train_ridge_meta_model(
        X_s2,
        y_s2,
        tree_models_s2,
        weather_features,
        id=id,
        stage=2,
    )

    # --- Diagnostics: Plot Residuals vs. Stage 2 Predictions ---
    # Use the correctly aligned X_s2 and filter for weather features for diagnostics
    meta_features_s2 = pd.DataFrame(index=y_s2.index)
    X_s2_for_diag = X_s2[weather_features]

    for name, (model, _, _) in tree_models_s2.items():
        if isinstance(model, xgb.Booster):
            dmatrix = xgb.DMatrix(X_s2_for_diag, enable_categorical=True)
            meta_features_s2[name] = model.predict(dmatrix)
        else:
            meta_features_s2[name] = model.predict(X_s2_for_diag)
    
    preds_s2 = ridge_model_s2.predict(meta_features_s2)

    plt.figure(figsize=(12, 7))
    # y_s2 contains the actual residuals, which is what preds_s2 is trying to predict
    plt.scatter(y_s2, preds_s2, alpha=0.5, label="Stage 2 Preds vs. Actual Residuals")
    plt.plot([y_s2.min(), y_s2.max()], [y_s2.min(), y_s2.max()], 'r--', label="Ideal Fit")
    plt.xlabel("Actual Residuals (Stage 1 Errors)")
    plt.ylabel("Predicted Residuals (Stage 2 Predictions)")
    plt.title(f"Stage 2 Diagnostics: Residuals vs. Predictions (ID: {id})")
    plt.legend()
    plt.grid(True)
    # Corrected save path
    filepath = Config.ENSEMBLE_RESULTS_DIR / "figures" / f"stage2_residuals_vs_preds_{id}.png"
    filepath.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(filepath)
    plt.close()


    models = {
        "stage1": {"tree_models": tree_models_s1, "ridge_model": ridge_model_s1},
        "stage2": {"tree_models": tree_models_s2, "ridge_model": ridge_model_s2},
    }

    return models
