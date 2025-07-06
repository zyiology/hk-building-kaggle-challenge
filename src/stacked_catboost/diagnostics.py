import logging
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import shap
from catboost import CatBoostRegressor

from src.config import Config

logger = logging.getLogger(__name__)


def plot_feature_importance(model, model_name: str, feature_names: list[str], id=""):
    """Plots and saves feature importances for a given model."""
    logger.info(f"Generating feature importance for {model_name}...")
    if isinstance(model, CatBoostRegressor):
        importance = model.get_feature_importance()
        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importance}
        ).sort_values(by="importance", ascending=False)
    else:
        logger.warning(f"Feature importance not supported for {model_name}")
        return

    # Save to CSV
    importance_path = (
        Config.STACKED_CATBOOST_RESULTS_DIR
        / f"feature_importance_{model_name}_{id}.csv"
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
        Config.STACKED_CATBOOST_RESULTS_DIR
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
        if isinstance(model, CatBoostRegressor):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sample)
        else:
            logger.warning(f"SHAP analysis not supported for {model_name}")
            return

        # Save SHAP values to CSV
        shap_df = pd.DataFrame(shap_values, columns=feature_names)
        shap_path = (
            Config.STACKED_CATBOOST_RESULTS_DIR / f"shap_values_{model_name}_{id}.csv"
        )
        shap_df.to_csv(shap_path, index=False)
        logger.info(f"Saved SHAP values to {shap_path}")

        # Generate and save SHAP summary plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_sample, plot_type="dot", show=False)
        plt.title(f"SHAP Summary Plot - {model_name}")
        plt.tight_layout()
        plot_path = (
            Config.STACKED_CATBOOST_RESULTS_DIR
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

        y_pred_b = y_pred[building_mask]
        residuals_b = residuals[building_mask]

        # Residuals vs. Predicted
        plt.figure(figsize=(10, 6))
        sns.scatterplot(x=y_pred_b, y=residuals_b, alpha=0.5)
        plt.axhline(0, color="red", linestyle="--")
        plt.xlabel("Predicted Values")
        plt.ylabel("Residuals")
        plt.title(f"Residuals vs. Predicted - {model_name} (Building {building_id})")
        plt.tight_layout()
        res_vs_pred_path = (
            Config.STACKED_CATBOOST_RESULTS_DIR
            / "figures"
            / f"residuals_vs_predicted_{model_name}_bldg_{building_id}.png"
        )
        res_vs_pred_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(res_vs_pred_path)
        plt.close()
