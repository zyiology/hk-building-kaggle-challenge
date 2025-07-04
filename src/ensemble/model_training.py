import logging
import matplotlib.pyplot as plt
import pandas as pd

from src.ensemble.train_model import tune_and_train, train_model_cv
from src.ensemble.ridge import train_ridge
from src.config import Config
from src.ensemble.diagnostics import (
    plot_feature_importance,
    analyze_shap_values,
    log_ridge_coefficients,
    plot_residuals,
)

logger = logging.getLogger(__name__)


def train_tree_models(X, y, existing_models=None, quick_train=True, id=""):
    """Train or fine-tune XGBoost, LightGBM, and CatBoost models."""
    logger.info("Training tree-based models...")

    # Define hyperparameter grids
    fast_grids = {
        "xgboost": {
            "max_depth": [6],
            "eta": [0.05],
            "subsample": [0.7],
            "colsample_bytree": [0.7],
            "alpha": [0.0],
        },
        "lightgbm": {
            "num_leaves": [60],
            "learning_rate": [0.05],
            "feature_fraction": [0.8],
            "bagging_fraction": [0.8],
            "bagging_freq": [1],
        },
        "catboost": {
            "depth": [6],
            "learning_rate": [0.05],
            "l2_leaf_reg": [1],
            "subsample": [0.8],
        },
    }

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

    # Model configurations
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
    feature_names = list(X.columns)
    # Take a sample for SHAP analysis to speed up computation
    X_sample = X.sample(n=min(1000, len(X)), random_state=Config.RANDOM_SEED)

    for name, config in model_configs.items():
        existing_model = None
        run_hyperparameter_tuning = True
        cv_strategy = "grouped"
        if existing_models:
            logger.info(f"Fine-tuning {name} model...")
            existing_model, params, _ = existing_models[name]
            config["param_grid"] = {k: [v] for k, v in params.items()}
            run_hyperparameter_tuning = False
            cv_strategy = "timeseries"
        else:
            logger.info(f"Training {name} model from scratch...")

        model, final_params, best_rounds = tune_and_train(
            X,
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

        # --- Diagnostics ---
        plot_feature_importance(model, name, feature_names, id=id)
        analyze_shap_values(model, name, X_sample, feature_names, id=id)

    return trained_models


def train_ridge_model(X, y, tree_models, timegpt_series_dict=None, id=""):
    """Train a Ridge regression model as a meta-learner."""
    logger.info("Training Ridge Regression model...")

    # Sort X and y to ensure order is consistent for numpy assignment
    X = X.sort_index()
    y = y.sort_index()

    # Get OOF predictions
    oof_preds = {}
    for name, (model, params, best_rounds) in tree_models.items():
        preds, _ = train_model_cv(
            X,
            y,
            model_type=name,
            params=params,
            num_boost_round=best_rounds,
            early_stopping_rounds=50,
            cv_strategy="grouped" if y.name != "y_new" else "adaptive",
            n_splits=5,
            plot_oof=True,  # Enable plotting for OOF
            run_diagnostics=True,  # Enable residual diagnostics
        )
        oof_preds[name] = preds

    # Create meta-training set
    Xy_meta_train = pd.DataFrame(oof_preds)

    # Use .to_numpy() to assign based on order, bypassing index alignment issues
    Xy_meta_train["y"] = y.to_numpy()
    Xy_meta_train[Config.BUILDING_ID_COL] = X[Config.BUILDING_ID_COL].to_numpy()

    if timegpt_series_dict:
        logger.info("Integrating TimeGPT OOF predictions...")
        # Create an empty series with the same index as Xy_meta_train to hold TimeGPT preds
        timegpt_preds_aligned = pd.Series(
            index=Xy_meta_train.index, name="timegpt", dtype=float
        )
        for building_id, series in timegpt_series_dict.items():
            # Get the index for the current building in the main dataframe
            building_idx = Xy_meta_train[
                Xy_meta_train[Config.BUILDING_ID_COL] == building_id
            ].index
            # Find the intersection of indices between the building's data and the prediction series
            common_idx = building_idx.intersection(series.index)
            # Align and assign the predictions
            timegpt_preds_aligned.loc[common_idx] = series.loc[common_idx]

        Xy_meta_train = Xy_meta_train.join(timegpt_preds_aligned, how="left")

    Xy_meta_train = Xy_meta_train.dropna()

    # plot Xy_meta_train, separate plot for each building_id
    logger.info("Plotting meta-training set OOF predictions against actuals...")
    unique_buildings = Xy_meta_train[Config.BUILDING_ID_COL].unique()

    for building in unique_buildings:
        building_df = Xy_meta_train[
            Xy_meta_train[Config.BUILDING_ID_COL] == building
        ].sort_index()

        plt.figure(figsize=(18, 8))
        plt.plot(
            building_df.index,
            building_df["y"],
            label="Actual Values",
            alpha=0.8,
            color="black",
        )
        for model_name in tree_models.keys():
            plt.plot(
                building_df.index,
                building_df[model_name],
                label=f"{model_name} OOF Preds",
                linestyle="--",
                alpha=0.7,
            )

        if "timegpt" in building_df.columns:
            plt.plot(
                building_df.index,
                building_df["timegpt"],
                label="TimeGPT OOF Preds",
                linestyle=":",
                color="orange",
                alpha=0.7,
            )
        plt.title(f"Meta-Learner OOF Training Data for Building: {building}")
        plt.xlabel("Timestamp")
        plt.ylabel("Cooling Load")
        plt.legend()
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.tight_layout()
        filepath = Config.ENSEMBLE_RESULTS_DIR / "figures" / f"meta_oof_{building}.png"
        filepath.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(filepath)
        plt.close()  # Close the plot to avoid displaying it immediately

    X_meta_train = Xy_meta_train.drop(columns=["y", Config.BUILDING_ID_COL])
    y_meta_train = Xy_meta_train["y"]

    # Train Ridge model
    ridge_default_params = {"fit_intercept": True}
    ridge_model = train_ridge(X_meta_train, y_meta_train, ridge_default_params)

    # --- Diagnostics ---
    log_ridge_coefficients(ridge_model, list(X_meta_train.columns), id=id)

    return ridge_model
