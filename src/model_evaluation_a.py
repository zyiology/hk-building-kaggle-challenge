import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error
from src.utils import calc_cooling_load_df
from pathlib import Path


def nrmse(y_true, y_pred):
    """Calculates Normalized Root Mean Squared Error (NRMSE)."""
    # Normalize by the range of the true values or std deviation
    # Using range: max(y_true) - min(y_true)
    # Using std: np.std(y_true)
    # The competition brief should specify the normalization factor. Assuming range for now.
    if isinstance(y_true, pd.Series):
        y_true = y_true.values
    else:
        raise ValueError("y_true must be a pandas Series or numpy array")
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values
    else:
        raise ValueError("y_pred must be a pandas Series or numpy array")

    if len(y_true) == 0:
        return np.nan

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))  # type: ignore
    range_y_true = np.max(y_true) - np.min(y_true)  # type: ignore
    if range_y_true == 0:  # Avoid division by zero if all true values are the same
        return (
            np.nan if rmse > 0 else 0.0
        )  # If RMSE is also 0, then prediction is perfect
    return rmse / range_y_true


def mape(y_true, y_pred):
    """Calculates Mean Absolute Percentage Error (MAPE)."""
    if isinstance(y_true, pd.Series):
        y_true = y_true.values
    if isinstance(y_pred, pd.Series):
        y_pred = y_pred.values
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    non_zero_mask = y_true != 0
    if not np.any(non_zero_mask):  # All true values are zero
        return np.nan if np.any(y_pred != 0) else 0.0
    return (
        np.mean(
            np.abs(
                (y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask]
            )
        )
        * 100
    )


def evaluate_predictions(
    actuals_df: pd.DataFrame, predictions_df: pd.DataFrame, metrics_list: list
) -> dict:
    """Evaluates predictions against actuals for specified metrics."""
    print("Evaluating predictions...")
    results = {}

    # Ensure columns match and are in the same order
    common_columns = actuals_df.columns.intersection(predictions_df.columns)
    actuals_df = actuals_df[common_columns]
    predictions_df = predictions_df[common_columns]

    for col in common_columns:
        y_true = actuals_df[col]
        y_pred = predictions_df[col]
        col_metrics = {}
        if "nrmse" in metrics_list:
            col_metrics["nrmse"] = nrmse(y_true, y_pred)
        if "mae" in metrics_list:
            col_metrics["mae"] = mean_absolute_error(y_true, y_pred)
        if "mape" in metrics_list:
            col_metrics["mape"] = mape(y_true, y_pred)
        # Add other metrics like directional accuracy
        results[col] = col_metrics

    # Calculate overall average metrics if meaningful
    overall_metrics = {}
    for metric_name in metrics_list:
        metric_values = [
            results[col][metric_name]
            for col in common_columns
            if metric_name in results[col] and not np.isnan(results[col][metric_name])
        ]
        if metric_values:
            overall_metrics[f"average_{metric_name}"] = np.mean(metric_values)
    results["overall"] = overall_metrics

    # calculate total cooling load from the actuals and predictions
    actuals_df = calc_cooling_load_df.process_df(actuals_df)
    predictions_df = calc_cooling_load_df.process_df(predictions_df)

    # Calculate NRMSE for total cooling load
    if (
        "total_cooling_load" in actuals_df.columns
        and "total_cooling_load" in predictions_df.columns
    ):
        total_nrmse = nrmse(
            actuals_df["total_cooling_load"], predictions_df["total_cooling_load"]
        )
        results["overall"]["average_total_nrmse"] = total_nrmse
        print(f"Total NRMSE: {total_nrmse:.4f}")
    else:
        print("Total cooling load columns not found in actuals or predictions.")

    # save dfs to csv files for debugging
    output_dir = Path("results") / "building_a_autoregressive" / "evaluation"
    output_dir.mkdir(parents=True, exist_ok=True)
    actuals_df.to_csv(output_dir / "actuals.csv", index=False)
    predictions_df.to_csv(output_dir / "predictions.csv", index=False)

    print("Evaluation complete.")
    return results


def analyze_residuals(actuals_df: pd.DataFrame, predictions_df: pd.DataFrame):
    """Performs residual analysis (e.g., plots, autocorrelation)."""
    print("Analyzing residuals (placeholder)...")
    # Placeholder: Implement residual calculation and analysis
    # residuals_df = actuals_df - predictions_df
    # For each column:
    #   Plot residuals over time
    #   Plot histogram of residuals
    #   Plot ACF/PACF of residuals
    # return residuals_df
    return actuals_df - predictions_df  # Basic residual calculation


def get_feature_importance(model_info: dict, model_name: str):
    """Extracts feature importance or coefficients if applicable."""
    print(f"Getting feature importance for {model_name} (placeholder)...")
    # Placeholder: Implement based on model type
    # if model_name == "var" or model_name == "linear_ar":
    #   return model_info.get("summary") # Or parse coefficients
    # if model_name is an sklearn model:
    #   return model_info.feature_importances_
    return {"importance": "Not implemented yet"}
