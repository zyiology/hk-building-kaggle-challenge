"""
Script to visualize LSTM prediction results against actual cooling load data.

This script loads the original Building A data, calculates total cooling load,
and creates a visualization showing both the historical data and LSTM predictions
for the test period.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path
from src.data_processing_a import load_data


def load_original_data(file_path: str) -> pd.DataFrame:
    """Load and process original building data."""
    df = load_data(file_path)

    # Resample to hourly means to match LSTM processing
    df = df.resample("h").mean()

    # Calculate total cooling load (sum of all cooling load columns)
    cooling_cols = [c for c in df.columns if "cooling_load" in c]
    df["total_cooling_load"] = df[cooling_cols].sum(axis=1)

    return df


def load_predictions(pred_file_path: str) -> pd.DataFrame:
    """Load LSTM predictions."""
    pred_df = pd.read_csv(pred_file_path, parse_dates=["record_timestamp"])
    pred_df.set_index("record_timestamp", inplace=True)
    return pred_df


def create_visualization(
    original_df: pd.DataFrame, pred_df: pd.DataFrame, output_path: Path
):
    """Create comprehensive visualization of actual vs predicted cooling loads."""

    # Set up the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))

    # Plot 1: Full time series with test period highlighted
    ax1.plot(
        original_df.index,
        original_df["total_cooling_load"],
        label="Actual Cooling Load",
        color="blue",
        alpha=0.7,
        linewidth=1,
    )

    # Highlight the test period
    test_start = pred_df.index.min()
    test_end = pred_df.index.max()
    ax1.axvspan(
        test_start, test_end, alpha=0.2, color="red", label="Test Period (30 days)"
    )

    ax1.set_title(
        "Building A: Total Cooling Load - Full Time Series",
        fontsize=14,
        fontweight="bold",
    )
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Cooling Load")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Format x-axis
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax1.tick_params(axis="x", rotation=45)

    # Plot 2: Detailed view of test period
    # Get actual data for test period
    test_actual = original_df.loc[test_start:test_end, "total_cooling_load"]

    ax2.plot(
        test_actual.index,
        test_actual.values,
        label="Actual",
        color="blue",
        linewidth=2,
        alpha=0.8,
    )
    ax2.plot(
        pred_df.index,
        pred_df["predicted"],
        label="LSTM Prediction",
        color="red",
        linewidth=2,
        alpha=0.8,
    )

    ax2.set_title(
        "Building A: LSTM Predictions vs Actual (Test Period)",
        fontsize=14,
        fontweight="bold",
    )
    ax2.set_xlabel("Date")
    ax2.set_ylabel("Cooling Load")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Format x-axis for test period
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
    ax2.tick_params(axis="x", rotation=45)

    # Add performance metrics as text
    # Calculate metrics for overlapping period
    overlap_start = max(test_actual.index.min(), pred_df.index.min())
    overlap_end = min(test_actual.index.max(), pred_df.index.max())

    actual_overlap = test_actual.loc[overlap_start:overlap_end]
    pred_overlap = pred_df.loc[overlap_start:overlap_end, "predicted"]

    # Align the data
    common_index = actual_overlap.index.intersection(pred_overlap.index)
    if len(common_index) > 0:
        y_true = actual_overlap.loc[common_index].values
        y_pred = pred_overlap.loc[common_index].values

        # Calculate metrics
        mse = np.mean((y_true - y_pred) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(y_true - y_pred))

        # Calculate NRMSE (normalized by range)
        y_range = y_true.max() - y_true.min()
        nrmse = rmse / y_range if y_range > 0 else np.inf

        # Add text box with metrics
        metrics_text = f"RMSE: {rmse:.2f}\nMAE: {mae:.2f}\nNRMSE: {nrmse:.4f}"
        ax2.text(
            0.02,
            0.98,
            metrics_text,
            transform=ax2.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

    plt.tight_layout()

    # Save the plot
    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Plot saved to: {output_path}")

    plt.show()


def create_residual_analysis(
    original_df: pd.DataFrame, pred_df: pd.DataFrame, output_path: Path
):
    """Create residual analysis plots."""

    # Get overlapping data
    test_start = pred_df.index.min()
    test_end = pred_df.index.max()
    test_actual = original_df.loc[test_start:test_end, "total_cooling_load"]

    # Align data
    common_index = test_actual.index.intersection(pred_df.index)
    if len(common_index) == 0:
        print("No overlapping data found for residual analysis")
        return

    y_true = test_actual.loc[common_index].values
    y_pred = pred_df.loc[common_index, "predicted"].values
    residuals = y_true - y_pred

    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))

    # Residuals over time
    ax1.plot(common_index, residuals, alpha=0.7)
    ax1.axhline(y=0, color="red", linestyle="--", alpha=0.8)
    ax1.set_title("Residuals Over Time")
    ax1.set_xlabel("Date")
    ax1.set_ylabel("Actual - Predicted")
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis="x", rotation=45)

    # Scatter plot: Predicted vs Actual
    ax2.scatter(y_pred, y_true, alpha=0.6)
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax2.plot([min_val, max_val], [min_val, max_val], "r--", alpha=0.8)
    ax2.set_xlabel("Predicted")
    ax2.set_ylabel("Actual")
    ax2.set_title("Predicted vs Actual")
    ax2.grid(True, alpha=0.3)

    # Residuals histogram
    ax3.hist(residuals, bins=30, alpha=0.7, edgecolor="black")
    ax3.axvline(x=0, color="red", linestyle="--", alpha=0.8)
    ax3.set_xlabel("Residuals")
    ax3.set_ylabel("Frequency")
    ax3.set_title("Residuals Distribution")
    ax3.grid(True, alpha=0.3)

    # Q-Q plot (simplified)
    from scipy import stats

    stats.probplot(residuals, dist="norm", plot=ax4)
    ax4.set_title("Q-Q Plot (Normal Distribution)")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
        print(f"Residual analysis plot saved to: {output_path}")

    plt.show()


def main():
    """Main function to create all visualizations."""

    # File paths
    data_file = "data/cooling_load_calculated/Building_A_summary_table.csv"
    pred_file = "results/lstm_predictions.csv"

    # Output directory
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original building data...")
    original_df = load_original_data(data_file)

    print("Loading LSTM predictions...")
    pred_df = load_predictions(pred_file)

    print("Creating main visualization...")
    create_visualization(
        original_df, pred_df, output_path=output_dir / "lstm_results_visualization.png"
    )

    print("Creating residual analysis...")
    create_residual_analysis(
        original_df, pred_df, output_path=output_dir / "lstm_residual_analysis.png"
    )

    print("Visualization complete!")


if __name__ == "__main__":
    main()
