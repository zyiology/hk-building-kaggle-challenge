# usage: python -m scripts.plot_indiv_model_preds

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DIR = Path("results") / "ensemble"
for building_id in ["A", "B", "C", "D"]:
    csv_filepath = DIR / f"{building_id}_indiv_model_preds.csv"
    if not csv_filepath.exists():
        print(f"File {csv_filepath} does not exist.")
        continue

    df = pd.read_csv(csv_filepath)

    # df contains 4 columns: xgboost,lightgbm,catboost,timegpt
    # timestamp is missing, just use index as timestamp

    df["timestamp"] = pd.date_range(start="2025-01-01", periods=len(df), freq="h")
    df.set_index("timestamp", inplace=True)

    # Plot all models on same figure
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in df.columns:
        ax.plot(df.index, df[col], label=col)
    ax.set_title(f"Individual Model Predictions for Building {building_id}")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Predicted Cooling Load")
    ax.legend()
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
