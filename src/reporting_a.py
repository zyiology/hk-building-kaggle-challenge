import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json


def generate_performance_summary_table(evaluation_summary: dict, output_dir: str):
    """Generates and saves a tabular summary of model performance."""
    print("Generating performance summary table...")
    # Convert dict to DataFrame for easier display/saving
    # Example: rows are models, columns are metrics (avg_nrmse, avg_mae, etc.)
    # Or rows are per-variable metrics, multi-indexed by model

    summary_data = []
    for model_name, metrics_by_var in evaluation_summary.items():
        overall_metrics = metrics_by_var.get("overall", {})
        row = {"model": model_name}
        row.update(overall_metrics)  # Add overall metrics
        # Optionally add per-variable metrics if desired in a flat table
        # for var, var_metrics in metrics_by_var.items():
        #     if var != "overall":
        #         for metric_name, val in var_metrics.items():
        #             row[f"{var}_{metric_name}"] = val
        summary_data.append(row)

    summary_df = pd.DataFrame(summary_data)
    if not summary_df.empty:
        summary_df = summary_df.set_index("model")

    os.makedirs(output_dir, exist_ok=True)
    summary_df.to_csv(os.path.join(output_dir, "performance_summary.csv"))
    print(
        f"Performance summary saved to {os.path.join(output_dir, 'performance_summary.csv')}"
    )
    print(summary_df)


def plot_predictions_vs_actuals(
    actuals_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    model_name: str,
    output_dir: str,
):
    """Plots predictions vs. actuals for each variable and saves them."""
    print(f"Plotting predictions vs. actuals for {model_name}...")
    os.makedirs(os.path.join(output_dir, model_name, "prediction_plots"), exist_ok=True)

    common_columns = actuals_df.columns.intersection(predictions_df.columns)

    for col in common_columns:
        plt.figure(figsize=(15, 6))
        plt.plot(actuals_df.index, actuals_df[col], label="Actual", alpha=0.7)
        plt.plot(
            predictions_df.index,
            predictions_df[col],
            label="Predicted",
            linestyle="--",
            alpha=0.7,
        )
        plt.title(f"{model_name} - Predictions vs. Actuals for {col}")
        plt.xlabel("Time")
        plt.ylabel("Value")
        plt.legend()
        plt.tight_layout()
        plot_path = os.path.join(
            output_dir, model_name, "prediction_plots", f"{col}_pred_vs_actual.png"
        )
        plt.savefig(plot_path)
        plt.close()
        print(f"  Saved plot: {plot_path}")


def plot_residuals(
    actuals_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    model_name: str,
    output_dir: str,
):
    """Plots residual analysis (e.g., residuals over time, histogram)."""
    print(f"Plotting residuals for {model_name} (placeholder)...")
    # Placeholder: Implement residual plotting
    # residuals_df = actuals_df - predictions_df
    # os.makedirs(os.path.join(output_dir, model_name, "residual_plots"), exist_ok=True)
    # for col in residuals_df.columns:
    #   plt.figure(figsize=(15, 6))
    #   plt.plot(residuals_df.index, residuals_df[col], label=f'Residuals ({col})')
    #   plt.axhline(0, color='red', linestyle='--')
    #   plt.title(f'{model_name} - Residuals for {col}')
    #   plt.savefig(os.path.join(output_dir, model_name, "residual_plots", f"{col}_residuals_ts.png"))
    #   plt.close()

    #   plt.figure(figsize=(8, 6))
    #   sns.histplot(residuals_df[col], kde=True)
    #   plt.title(f'{model_name} - Residual Distribution for {col}')
    #   plt.savefig(os.path.join(output_dir, model_name, "residual_plots", f"{col}_residuals_dist.png"))
    #   plt.close()


def document_run_details(config: dict, evaluation_summary: dict, output_dir: str):
    """Saves configuration and high-level results to a file."""
    print("Documenting run details...")
    os.makedirs(output_dir, exist_ok=True)
    run_details = {
        "configuration": config,
        "evaluation_summary": evaluation_summary,
        # Add model-specific details if needed, e.g., from model_info
    }
    with open(os.path.join(output_dir, "run_details.json"), "w") as f:
        json.dump(
            run_details, f, indent=4, default=str
        )  # default=str for non-serializable items like pd.Timestamp
    print(f"Run details saved to {os.path.join(output_dir, 'run_details.json')}")
