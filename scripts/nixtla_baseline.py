import pandas as pd
import nixtla
import numpy as np
from sklearn.metrics import mean_squared_error
from src.data_processing_a import load_data
import os
from src.xgboost import data_preprocessing


def test_nixtla():
    # if raw forecast not done, do it
    # Load and preprocess data
    df = load_data("data/cooling_load_calculated/Building_A_summary_table.csv")
    df = df.resample("h").mean()
    # Calculate total cooling load
    cooling_cols = [c for c in df.columns if "cooling_load" in c]
    df["total_cooling_load"] = df[cooling_cols].sum(axis=1)

    # Split into train and test (last 30 days)
    last = df.index.max()
    start = last - pd.Timedelta(days=30)
    test_df = df[start:]
    train_df = df[:start]

    if not os.path.exists("data/nixtla_forecast.csv"):
        with open(".nixtla-api", "r") as f:
            api_key = f.read().strip()

        # Forecast with Nixtla
        client = nixtla.NixtlaClient(api_key=api_key)
        train_reset = train_df.reset_index()
        forecast_df = client.forecast(
            train_reset,
            h=720,
            freq="1H",
            target_col="total_cooling_load",
            time_col="record_timestamp",
        )
        # Save raw forecast
        forecast_df.to_csv("data/nixtla_forecast.csv", index=False)
    else:
        forecast_df = pd.read_csv("data/nixtla_forecast.csv")
        forecast_df["record_timestamp"] = pd.to_datetime(
            forecast_df["record_timestamp"], format="%Y-%m-%d %H:%M:%S"
        )

    # if any TimeGPT values are negative, set them to 0
    forecast_df["TimeGPT"] = forecast_df["TimeGPT"].clip(lower=0)

    # Prepare for evaluation
    eval_actual = test_df.reset_index()[["record_timestamp", "total_cooling_load"]]
    eval_actual = eval_actual.rename(columns={"total_cooling_load": "actual"})
    eval_pred = forecast_df[["record_timestamp", "TimeGPT"]]
    eval_pred = eval_pred.rename(columns={"TimeGPT": "pred"})
    eval = pd.merge(eval_actual, eval_pred, on="record_timestamp", how="inner")

    # Compute NRMSE
    y_true = eval["actual"]
    y_pred = eval["pred"]
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nrmse = rmse / (y_true.max() - y_true.min())
    print(f"NRMSE: {nrmse:.4f}")


# non clipped: NRMSE: 0.2158
# clipped: NRMSE: 0.2082


def submission_nixtla():
    """
    Generate a submission file using Nixtla's forecast for all buildings (A, B, C, D).
    Output: data/test.csv with columns: building_id, prediction_time, predicted_load
    """
    import pandas as pd
    import os
    import nixtla

    from utilsforecast.evaluation import evaluate
    from utilsforecast.plotting import plot_series
    from utilsforecast.losses import mae, rmse

    building_info = {
        "A": {
            "file": "data/cooling_load_calculated/Building_A_summary_table.csv",
            "forecast_start": pd.Timestamp("2025-01-01 00:00:00"),
            "forecast_end": pd.Timestamp("2025-01-30 23:00:00"),
        },
        # "B": {
        #     "file": "data/cooling_load_calculated/Building_B_summary_table.csv",
        #     "forecast_start": pd.Timestamp("2025-01-01 00:00:00"),
        #     "forecast_end": pd.Timestamp("2025-01-30 23:00:00"),
        # },
        # "C": {
        #     "file": "data/cooling_load_calculated/Building_C_summary_table.csv",
        #     "forecast_start": pd.Timestamp("2024-06-01 00:00:00"),
        #     "forecast_end": pd.Timestamp("2024-06-30 23:00:00"),
        # },
        # "D": {
        #     "file": "data/cooling_load_calculated/Building_D_summary_table.csv",
        #     "forecast_start": pd.Timestamp("2024-06-01 00:00:00"),
        #     "forecast_end": pd.Timestamp("2024-06-30 23:00:00"),
        # },
    }

    submission_rows = []

    for bldg, info in building_info.items():
        # df = load_data(info["file"])
        df, _ = data_preprocessing.preprocess_data_building(info["file"])

        # prune df to last row with total cooling load
        last_timestamp = df.index[df["total_cooling_load"].notna()].max()
        df_pruned = df.loc[:last_timestamp].copy()

        # change any NaN values in total_cooling_load to 0
        df_pruned["total_cooling_load"] = df_pruned["total_cooling_load"].fillna(0)

        # rename timestamp (index) column to record_timestamp
        df_pruned.index.name = "record_timestamp"
        df.index.name = "record_timestamp"

        # retrieve future exogenous variables
        future_first_timestamp = df_pruned.index.max() + pd.Timedelta(hours=1)

        # Forecast horizon
        # h = int(
        #     (info["forecast_end"] - info["forecast_start"]).total_seconds() // 3600
        #     + 24  # 1 days buffer
        # )

        # future_last_timestamp = future_first_timestamp + pd.Timedelta(hours=h - 1)

        future_exog = df.loc[future_first_timestamp:].copy()
        future_exog = future_exog.drop(columns=["total_cooling_load"], errors="ignore")
        future_exog = future_exog.reset_index()

        h = len(future_exog)

        # Use cached forecast if available, else run Nixtla
        forecast_path = f"data/nixtla_forecast_{bldg}.csv"
        FORCE_OVERWRITE = True
        if os.path.exists(forecast_path) and not FORCE_OVERWRITE:
            forecast_df = pd.read_csv(forecast_path)
            forecast_df["record_timestamp"] = pd.to_datetime(
                forecast_df["record_timestamp"]
            )
        else:
            with open(".nixtla-api", "r") as f:
                api_key = f.read().strip()
            client = nixtla.NixtlaClient(api_key=api_key)
            train_reset = df_pruned.reset_index()
            forecast_df = client.forecast(
                df=train_reset,
                # X_df=future_exog,
                h=h,
                freq="h",
                target_col="total_cooling_load",
                time_col="record_timestamp",
                finetune_steps=1,
                finetune_loss="rmse",
                finetune_depth=2,
                # model="timegpt-1-long-horizon",
            )
            forecast_df.to_csv(forecast_path, index=False)

        # Filter forecast to required range
        forecast_df["record_timestamp"] = pd.to_datetime(
            forecast_df["record_timestamp"]
        )
        mask = (forecast_df["record_timestamp"] >= info["forecast_start"]) & (
            forecast_df["record_timestamp"] <= info["forecast_end"]
        )
        forecast_df = forecast_df.loc[mask]
        forecast_df = forecast_df.reset_index(drop=True)

        # Ensure TimeGPT is non-negative
        forecast_df["TimeGPT"] = forecast_df["TimeGPT"].clip(lower=0)

        # Build submission rows
        for idx, row in forecast_df.iterrows():
            building_id = f"Building{bldg}_{idx + 1}"
            prediction_time = row["record_timestamp"]
            predicted_load = row["TimeGPT"]
            submission_rows.append(
                {
                    "building_id": building_id,
                    "prediction_time": prediction_time,
                    "predicted_load": predicted_load,
                }
            )
    # Create DataFrame and save
    submission_df = pd.DataFrame(submission_rows)
    submission_df.to_csv("data/test.csv", index=False)
    print("Submission file saved to data/test.csv")


if __name__ == "__main__":
    # test_nixtla()
    submission_nixtla()
