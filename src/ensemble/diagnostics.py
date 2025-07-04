import logging
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

from src.config import Config

logger = logging.getLogger(__name__)


def plot_feature_importance(model, model_name: str, feature_names: list[str], id=""):
    """Plots and saves feature importances for a given model."""
    logger.info(f"Generating feature importance for {model_name}...")
    if isinstance(model, xgb.Booster):
        importance = model.get_score(importance_type="gain")
        importance_df = pd.DataFrame(
            {"feature": importance.keys(), "importance": importance.values()}
        ).sort_values(by="importance", ascending=False)
    elif isinstance(model, lgb.Booster):
        importance = model.feature_importance(importance_type="gain")
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importance}
        ).sort_values(by="importance", ascending=False)
    elif isinstance(model, CatBoostRegressor):
        importance = model.get_feature_importance()
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importance}
        ).sort_values(by="importance", ascending=False)
    else:
        logger.warning(f"Feature importance not supported for {model_name}")
        return

    # Save to CSV
    importance_path = (
        Config.ENSEMBLE_RESULTS_DIR / f"feature_importance_{model_name}_{id}.csv"
    )
    importance_path.parent.mkdir(parents=True, exist_ok=True)
    importance_df.to_csv(importance_path, index=False)
    logger.info(f"Saved feature importances to {importance_path}")

    # Plot
    plt.figure(figsize=(12, 8))
    sns.barplot(x="importance", y="feature", data=importance_df.head(30))
    plt.title(f"Feature Importance (Gain) - {model_name}")
    plt.tight_layout()
    plot_path = (
        Config.ENSEMBLE_RESULTS_DIR
        / "figures"
        / f"feature_importance_{model_name}_{id}.png"
    )
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Saved feature importance plot to {plot_path}")


def analyze_shap_values(
    model, model_name: str, X_sample: pd.DataFrame, feature_names: list[str], id=""
):
    """Calculates and plots SHAP values."""
    logger.info(f"Calculating SHAP values for {model_name}...")
    try:
        if isinstance(model, (xgb.Booster, lgb.Booster)):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        elif isinstance(model, CatBoostRegressor):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        else:
            logger.warning(f"SHAP analysis not supported for {model_name}")
            return

        # Save SHAP values to CSV
        shap_df = pd.DataFrame(shap_values, columns=feature_names)
        shap_path = Config.ENSEMBLE_RESULTS_DIR / f"shap_values_{model_name}_{id}.csv"
        shap_df.to_csv(shap_path, index=False)
        logger.info(f"Saved SHAP values to {shap_path}")

        # Generate and save SHAP summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="dot", show=False)
        plt.title(f"SHAP Summary Plot - {model_name}")
        plt.tight_layout()
        plot_path = (
            Config.ENSEMBLE_RESULTS_DIR
            / "figures"
            / f"shap_summary_{model_name}_{id}.png"
        )
        plt.savefig(plot_path, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP summary plot to {plot_path}")

    except Exception as e:
        logger.error(f"Could not generate SHAP values for {model_name}: {e}")


def plot_residuals(
    y_true: pd.Series,
    y_pred: pd.Series,
    model_name: str,
    X_features: pd.DataFrame,
    building_ids: pd.Series,
):
    """Plots and saves residual diagnostics, separated by building."""
    logger.info(f"Generating residual plots for {model_name}...")
    residuals = y_true - y_pred
    unique_buildings = building_ids.unique()

    for building_id in unique_buildings:
        building_mask = building_ids == building_id
        if not building_mask.any():
            continue

        y_true_b = y_true[building_mask]
        y_pred_b = y_pred[building_mask]
        residuals_b = residuals[building_mask]
        # X_features_b = X_features.loc[building_mask]

        # Residuals vs. Predicted
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=y_pred_b, y=residuals_b, alpha=0.5)
        plt.axhline(0, color="red", linestyle="--")
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title(f"Residuals vs. Predicted - {model_name} (Building {building_id})")
        plt.tight_layout()
        res_vs_pred_path = (
            Config.ENSEMBLE_RESULTS_DIR
            / "figures"
            / f"residuals_vs_predicted_{model_name}_bldg_{building_id}.png"
        )
        res_vs_pred_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(res_vs_pred_path)
        plt.close()

        # this one isn't working yet because I'm not collecting X features correctly
        # Residuals vs. Key Features
        # key_features = ["hour_of_day", "day_of_week", "month"]
        # for feature in key_features:
        #     if feature in X_features_b.columns:
        #         plt.figure(figsize=(10, 6))
        #         sns.scatterplot(x=X_features_b[feature], y=residuals_b, alpha=0.5)
        #         plt.axhline(0, color="red", linestyle="--")
        #         plt.xlabel(f"Feature: {feature}")
        #         plt.ylabel("Residuals")
        #         plt.title(
        #             f"Residuals vs. {feature} - {model_name} (Building {building_id})"
        #         )
        #         plt.tight_layout()
        #         res_vs_feat_path = (
        #             Config.ENSEMBLE_RESULTS_DIR
        #             / "figures"
        #             / f"residuals_vs_{feature}_{model_name}_bldg_{building_id}.png"
        #         )
        #         plt.savefig(res_vs_feat_path)
        #         plt.close()


def log_ridge_coefficients(model, feature_names: list[str], id=""):
    """Logs and plots Ridge regression coefficients."""
    logger.info("Logging Ridge Regression coefficients...")
    coef_df = pd.DataFrame(
        {"feature": feature_names, "coefficient": model.coef_}
    ).sort_values(by="coefficient", ascending=False)

    # Save to CSV
    coef_path = Config.ENSEMBLE_RESULTS_DIR / f"ridge_coefficients_{id}.csv"
    coef_df.to_csv(coef_path, index=False)
    logger.info(f"Saved Ridge coefficients to {coef_path}")

    # Plot
    plt.figure(figsize=(10, 6))
    sns.barplot(x="coefficient", y="feature", data=coef_df)
    plt.title("Ridge Regression Coefficients (Meta-Learner)")
    plt.tight_layout()
    plot_path = Config.ENSEMBLE_RESULTS_DIR / "figures" / f"ridge_coefficients_{id}.png"
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(plot_path)
    plt.close()
    logger.info(f"Saved Ridge coefficients plot to {plot_path}")
