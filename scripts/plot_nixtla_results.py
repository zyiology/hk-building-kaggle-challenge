import pandas as pd
import matplotlib.pyplot as plt
from src.data_processing_a import load_data


def plot_nixtla_forecast(
    actual_path="data/cooling_load_calculated/Building_A_summary_table.csv",
    forecast_path="data/nixtla_forecast.csv",
    building_name="Building A",
):
    # Load actual data
    df = load_data(actual_path)
    df = df.resample("h").mean()
    cooling_cols = [c for c in df.columns if "cooling_load" in c]
    df["total_cooling_load"] = df[cooling_cols].sum(axis=1)

    # Define test period (last 30 days)
    last = df.index.max()
    start = last - pd.Timedelta(days=30)
    test_df = df[start:]

    # Load forecast
    forecast_df = pd.read_csv(forecast_path)
    forecast_df["record_timestamp"] = pd.to_datetime(forecast_df["record_timestamp"])
    forecast_df = forecast_df.set_index("record_timestamp")
    forecast_df["TimeGPT"] = forecast_df["TimeGPT"].clip(lower=0)

    # Align forecast with test set
    forecast_df = forecast_df.loc[start:last]

    # Plot
    plt.figure(figsize=(15, 6))
    plt.plot(
        df.index,
        df["total_cooling_load"],
        label="Actual (All Data)",
        color="gray",
        alpha=0.5,
    )
    plt.plot(
        test_df.index,
        test_df["total_cooling_load"],
        label="Actual (Test Set)",
        color="blue",
    )
    plt.plot(
        forecast_df.index,
        forecast_df["TimeGPT"],
        label="Nixtla Forecast",
        color="red",
        linestyle="--",
    )
    plt.title(f"{building_name} - Total Cooling Load: Actual vs. Nixtla Forecast")
    plt.xlabel("Timestamp")
    plt.ylabel("Total Cooling Load")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    plot_nixtla_forecast()
