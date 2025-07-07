#!/usr/bin/env python3
"""
Script to plot predicted total cooling load from test.csv along with historical cooling load data.

This script:
1. Loads historical cooling load data from the processed datasets
2. Loads predictions from test.csv
3. Calculates total cooling load per building per hour (sum of all chillers)
4. Creates plots showing historical data followed by predictions
5. Saves individual plots for each building and a combined plot

Author: Data Science Team
Date: 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import numpy as np
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# Configuration
plt.style.use("seaborn-v0_8")
sns.set_palette("husl")

# File paths
DATA_DIR = Path("data/cooling_load_calculated")
RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


def load_historical_data(building_id):
    """
    Load and process historical cooling load data for a building.

    Args:
        building_id (str): Building identifier (A, B, C, or D)

    Returns:
        pd.DataFrame: Processed historical data with datetime index and total cooling load
    """
    file_path = DATA_DIR / f"Building_{building_id}_summary_table.csv"

    if not file_path.exists():
        raise FileNotFoundError(f"Historical data file not found: {file_path}")

    # Load the data
    print(f"Loading historical data for Building {building_id}...")
    df = pd.read_csv(file_path)

    # Parse timestamp column
    df["datetime"] = pd.to_datetime(df["record_timestamp"], format="%d/%m/%Y %H:%M")

    # Find all cooling_load columns
    cooling_load_cols = [
        col for col in df.columns if "cooling_load" in col and "CHR-" in col
    ]
    print(f"  Found cooling load columns: {cooling_load_cols}")

    # Convert cooling load columns to numeric, handling any non-numeric values
    for col in cooling_load_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Calculate total cooling load (sum across all chillers)
    df["total_cooling_load"] = df[cooling_load_cols].sum(axis=1, skipna=True)

    # Set datetime as index and sort
    df = df.set_index("datetime").sort_index()

    # Resample to hourly data (taking mean of 15-minute intervals)
    df_hourly = df.resample("h").agg({"total_cooling_load": "mean"}).dropna()
    # df_hourly = df.resample("H").sum()

    print(f"  Processed {len(df_hourly)} hourly records")
    print(f"  Date range: {df_hourly.index.min()} to {df_hourly.index.max()}")

    return df_hourly


def load_predictions(test_csv_path):
    """
    Load and process predictions from test.csv.

    Args:
        test_csv_path (str): Path to test.csv file

    Returns:
        dict: Dictionary with building_id as keys and DataFrames as values
    """
    print("Loading predictions from test.csv...")
    df = pd.read_csv(test_csv_path)

    # Parse prediction_time
    df["datetime"] = pd.to_datetime(df["prediction_time"])

    # Extract building ID from building_id column
    if df["building_id"][0].startswith("Building"):
        df["building"] = df["building_id"].str.extract(r"Building([A-D])_")[0]
    else:
        df["building"] = df["building_id"].str.extract(r"([A-D])")[0]

    # Group by building
    predictions = {}
    for building in df["building"].unique():
        building_data = df[df["building"] == building].copy()
        building_data = building_data.set_index("datetime").sort_index()
        predictions[building] = building_data[["predicted_load"]]

        print(f"  Building {building}: {len(building_data)} predictions")
        print(
            f"    Date range: {building_data.index.min()} to {building_data.index.max()}"
        )

    return predictions


def plot_building_data(building_id, historical_data, predictions, save_path=None):
    """
    Create a plot for a single building showing historical data and predictions.

    Args:
        building_id (str): Building identifier
        historical_data (pd.DataFrame): Historical cooling load data
        predictions (pd.DataFrame): Prediction data
        save_path (str, optional): Path to save the plot
    """
    fig, ax = plt.subplots(figsize=(30, 16))

    # Plot historical data
    if not historical_data.empty:
        ax.plot(
            historical_data.index,
            historical_data["total_cooling_load"],
            color="steelblue",
            linewidth=1.5,
            label="Historical Data",
            alpha=0.8,
        )

        # Add a subtle background for historical period
        ax.axvspan(
            historical_data.index.min(),
            historical_data.index.max(),
            alpha=0.1,
            color="steelblue",
            label="Historical Period",
        )

    # Plot predictions
    if not predictions.empty:
        ax.plot(
            predictions.index,
            predictions["predicted_load"],
            color="orangered",
            linewidth=2,
            label="Predictions",
            alpha=0.9,
        )

        # Add a subtle background for prediction period
        ax.axvspan(
            predictions.index.min(),
            predictions.index.max(),
            alpha=0.1,
            color="orangered",
            label="Prediction Period",
        )

    # Formatting
    ax.set_title(
        f"Building {building_id}: Cooling Load Historical Data and Predictions",
        fontsize=16,
        fontweight="bold",
        pad=20,
    )
    ax.set_xlabel("Date", fontsize=12)
    ax.set_ylabel("Total Cooling Load (kW)", fontsize=12)
    ax.legend(fontsize=11, loc="upper right")
    ax.grid(True, alpha=0.3)

    # Format x-axis dates
    if not historical_data.empty and not predictions.empty:
        # Show more detailed dates when we have both historical and prediction data
        # ax.xaxis.set_major_locator(mdates.MonthLocator())
        # ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        # ax.xaxis.set_minor_locator(mdates.WeekdayLocator())

        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(locator))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))

    plt.xticks(rotation=45)
    plt.tight_layout()

    # Add summary statistics as text box
    stats_text = ""
    if not historical_data.empty:
        hist_mean = historical_data["total_cooling_load"].mean()
        hist_max = historical_data["total_cooling_load"].max()
        stats_text += f"Historical:\nMean: {hist_mean:.1f} kW\nMax: {hist_max:.1f} kW\n"

    if not predictions.empty:
        pred_mean = predictions["predicted_load"].mean()
        pred_max = predictions["predicted_load"].max()
        stats_text += (
            f"\nPredictions:\nMean: {pred_mean:.1f} kW\nMax: {pred_max:.1f} kW"
        )

    ax.text(
        0.02,
        0.98,
        stats_text,
        transform=ax.transAxes,
        fontsize=10,
        verticalalignment="top",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8),
    )

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved plot for Building {building_id}: {save_path}")

    return fig, ax


def create_combined_plot(historical_data_dict, predictions_dict, save_path=None):
    """
    Create a combined plot showing all buildings.

    Args:
        historical_data_dict (dict): Dictionary of historical data for each building
        predictions_dict (dict): Dictionary of predictions for each building
        save_path (str, optional): Path to save the plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()

    buildings = ["A", "B", "C", "D"]
    colors = ["steelblue", "forestgreen", "darkorange", "purple"]

    for i, building in enumerate(buildings):
        ax = axes[i]

        # Get data for this building
        hist_data = historical_data_dict.get(building, pd.DataFrame())
        pred_data = predictions_dict.get(building, pd.DataFrame())

        # Plot historical data
        if not hist_data.empty:
            ax.plot(
                hist_data.index,
                hist_data["total_cooling_load"],
                color=colors[i],
                linewidth=1.5,
                label="Historical",
                alpha=0.7,
            )

        # Plot predictions
        if not pred_data.empty:
            ax.plot(
                pred_data.index,
                pred_data["predicted_load"],
                color="red",
                linewidth=2,
                label="Predictions",
                alpha=0.9,
            )

        # Formatting
        ax.set_title(f"Building {building}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Date", fontsize=10)
        ax.set_ylabel("Cooling Load (kW)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Format dates
        if not hist_data.empty or not pred_data.empty:
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle(
        "Cooling Load: Historical Data and Predictions for All Buildings",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved combined plot: {save_path}")

    return fig, axes


def only_plot_predictions():
    test_csv_path = (
        "results/ensemble/20250704_123107_submission_zeroed_A040_B135_C095.csv"
    )
    test_csv_path2 = "results/test_xgboost23_zeroed_A200_C180.csv"
    # test_csv_path2 = "results/test_timegpt_edit.csv"
    label1 = "ensemble"
    label2 = "xgboost23"

    if not Path(test_csv_path).exists():
        print(f"Error: {test_csv_path} not found!")
        return

    if not Path(test_csv_path2).exists():
        print(f"Error: {test_csv_path2} not found!")
        return

    try:
        predictions_dict = load_predictions(test_csv_path)
        predictions_dict2 = load_predictions(test_csv_path2)
    except Exception as e:
        print(f"Error loading predictions: {e}")
        return

    fig, axes = plt.subplots(2, 2, figsize=(20, 12))
    axes = axes.flatten()
    buildings = ["A", "B", "C", "D"]
    csv1_color = "orangered"
    csv2_color = "darkgreen"
    for i, building in enumerate(buildings):
        ax = axes[i]

        # Get data for this building
        pred_data = predictions_dict.get(building, pd.DataFrame())
        pred_data2 = predictions_dict2.get(building, pd.DataFrame())

        # Plot predictions from first CSV
        if not pred_data.empty:
            ax.plot(
                pred_data.index,
                pred_data["predicted_load"],
                color=csv1_color,
                linewidth=2,
                label=label1,
                alpha=0.9,
            )

        # Plot predictions from second CSV
        if not pred_data2.empty:
            ax.plot(
                pred_data2.index,
                pred_data2["predicted_load"],
                color=csv2_color,
                linewidth=2,
                label=label2,
                alpha=0.9,
            )

        # Formatting
        ax.set_title(f"Building {building}", fontsize=14, fontweight="bold")
        ax.set_xlabel("Date", fontsize=10)
        ax.set_ylabel("Cooling Load (kW)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Format dates
        if not pred_data.empty or not pred_data2.empty:
            locator = mdates.AutoDateLocator()
            ax.xaxis.set_major_locator(locator)
            ax.xaxis.set_major_formatter(mdates.AutoDateFormatter(locator))
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45)

    plt.suptitle(
        "Cooling Load Predictions: XGBoost",
        fontsize=16,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    save_path = RESULTS_DIR / "all_buildings_predictions_comparison.png"
    if save_path:
        save_path = RESULTS_DIR / "all_buildings_predictions_comparison.png"
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved comparison plot: {save_path}")
    plt.show()


def main():
    """Main function to orchestrate the plotting process."""
    print("=== Cooling Load Prediction Visualization ===\n")

    # Check if test.csv exists
    test_csv_path = (
        "results/ensemble/20250704_123107_submission_zeroed_A040_B135_C095_replaceb.csv"
    )
    # test_csv_path = (
    #     "results/ensemble/20250704_123107_submission_zeroed_A040_B135_C095.csv"
    # )
    if not Path(test_csv_path).exists():
        print(f"Error: {test_csv_path} not found!")
        return

    # Load predictions
    try:
        predictions_dict = load_predictions(test_csv_path)
    except Exception as e:
        print(f"Error loading predictions: {e}")
        return

    # Load historical data for each building
    historical_data_dict = {}
    buildings = ["A", "B", "C", "D"]

    for building in buildings:
        try:
            historical_data_dict[building] = load_historical_data(building)
        except Exception as e:
            print(
                f"Warning: Could not load historical data for Building {building}: {e}"
            )
            historical_data_dict[building] = pd.DataFrame()

    print("\n=== Creating Individual Building Plots ===")

    # Create individual plots for each building
    for building in buildings:
        hist_data = historical_data_dict.get(building, pd.DataFrame())
        pred_data = predictions_dict.get(building, pd.DataFrame())

        if hist_data.empty and pred_data.empty:
            print(f"Skipping Building {building}: No data available")
            continue

        save_path = RESULTS_DIR / f"building_{building}_cooling_load_plot.png"
        plot_building_data(building, hist_data, pred_data, save_path)
        plt.show()

    print("\n=== Creating Combined Plot ===")

    # Create combined plot
    save_path = RESULTS_DIR / "all_buildings_cooling_load_combined.png"
    create_combined_plot(historical_data_dict, predictions_dict, save_path)
    plt.show()

    print("\n=== Summary ===")
    print(f"Plots saved to: {RESULTS_DIR.absolute()}")

    # Print summary statistics
    for building in buildings:
        hist_data = historical_data_dict.get(building, pd.DataFrame())
        pred_data = predictions_dict.get(building, pd.DataFrame())

        print(f"\nBuilding {building}:")
        if not hist_data.empty:
            print(f"  Historical data: {len(hist_data)} hours")
            print(
                f"  Historical mean load: {hist_data['total_cooling_load'].mean():.1f} kW"
            )
            print(
                f"  Historical max load: {hist_data['total_cooling_load'].max():.1f} kW"
            )

        if not pred_data.empty:
            print(f"  Predictions: {len(pred_data)} hours")
            print(f"  Predicted mean load: {pred_data['predicted_load'].mean():.1f} kW")
            print(f"  Predicted max load: {pred_data['predicted_load'].max():.1f} kW")


if __name__ == "__main__":
    main()
    # only_plot_predictions()
