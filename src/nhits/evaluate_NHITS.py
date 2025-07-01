import pandas as pd
import logging
from sklearn.metrics import mean_absolute_error
from neuralforecast import NeuralForecast
from src.config import Config
import matplotlib.pyplot as plt
from pathlib import Path

logger = logging.getLogger(__name__)


def evaluate_model_on_set(
    nf_model: NeuralForecast,
    static_df: pd.DataFrame,  # Full static_df, nf will filter
    ground_truth_df: pd.DataFrame,  # e.g. test_df or generalization_test_df
    set_name: str,
    history_df: pd.DataFrame,  # e.g. generalization_train_df
):
    """Predicts and evaluates the model on a given dataset."""
    logger.info(f"Evaluating model on {set_name}...")

    if ground_truth_df.empty:
        logger.warning(f"{set_name} is empty. Skipping evaluation.")
        return pd.DataFrame(), float("nan")

    if history_df.empty:
        logger.warning(
            f"History DataFrame is empty for {set_name}. Skipping evaluation."
        )
        return pd.DataFrame(), float("nan")

    # Filter static_df for unique_ids relevant to this evaluation set
    # Prediction target IDs come from ground_truth_df (for futr_df prediction)
    # or history_df (for df prediction)
    relevant_ids = ground_truth_df["unique_id"].unique()
    # if not history_df.empty:
    #     relevant_ids = history_df["unique_id"].unique()
    if set(relevant_ids) != set(history_df["unique_id"].unique()):
        logger.warning("Unique ids in ground_truth_df and history_df do not match.")

    # static_df_filtered_for_eval = static_df[static_df["unique_id"].isin(relevant_ids)]

    # check for any missing
    missing = nf_model.get_missing_future(futr_df=ground_truth_df, df=history_df)
    if missing is not None and not missing.empty:
        logger.warning(
            f"Missing future exogenous data for {set_name}: {missing}. "
            "This may affect predictions."
        )

    # Used for generalization: predict based on history_df, with future exog from ground_truth_df
    predictions_df = nf_model.predict(
        df=history_df,
        futr_df=ground_truth_df,
        static_df=static_df,
    )

    if not isinstance(predictions_df, pd.DataFrame):
        raise ValueError(
            f"Predictions for {set_name} are not a pandas DataFrame and could not be converted."
        )

    # Merge predictions with ground truth.
    # ground_truth_df contains 'y', 'ds', 'unique_id' and future exogenous.
    # predictions_df contains 'NHITS', 'ds', 'unique_id', and 'y' (copied from futr_df).
    eval_df = pd.merge(
        ground_truth_df,
        predictions_df[
            ["unique_id", "ds", "TCN"]
        ],  # Select only needed cols from prediction
        on=["unique_id", "ds"],
    )

    if "y" not in eval_df.columns or "TCN" not in eval_df.columns:
        logger.error(
            f"Merge for {set_name} failed or resulted in missing 'y' or 'TCN' columns. Eval_df columns: {eval_df.columns}"
        )
        if (
            "y_x" in eval_df.columns and "y_y" in eval_df.columns
        ):  # common pandas merge issue
            eval_df.rename(
                columns={"y_x": "y"}, inplace=True
            )  # y_x is from left table (ground_truth_df)
        else:
            return pd.DataFrame(), float("nan")

    try:
        mae = mean_absolute_error(eval_df["y"], eval_df["TCN"])
    except Exception as e:
        logger.error(f"MAE calculation failed for {set_name}. {e}")
        mae = float("nan")
    logger.info(f"{set_name} MAE: {mae:.4f}")
    return eval_df, mae


def plot_forecasts_for_meter(
    history_data: pd.DataFrame,  # DataFrame for the specific meter (ds, y)
    eval_data: pd.DataFrame,  # DataFrame for the specific meter (ds, y, NHITS)
    meter_id: str,
    output_dir: Path,
    plot_title_prefix: str,
):
    """Plots and saves forecast results for a single meter."""
    plt.figure(figsize=(25, 10))

    # Plot history
    plt.plot(history_data["ds"], history_data["y"], label="History", color="blue")

    # Plot ground truth for the forecast period
    plt.plot(
        eval_data["ds"],
        eval_data["y"],
        label="Ground Truth",
        color="black",
        linewidth=1.5,
    )

    # Plot predictions
    plt.plot(
        eval_data["ds"],
        eval_data["TCN"],
        label="Prediction (TCN)",
        color="red",
        linestyle="--",
    )

    plt.title(f"{plot_title_prefix} for Meter: {meter_id}")
    plt.xlabel("Timestamp")
    plt.ylabel(
        "Chilledwater Demand"
    )  # Consider making this configurable if target changes
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.tight_layout()

    safe_meter_id = str(meter_id).replace("/", "_").replace("\\", "_")
    filename_suffix = plot_title_prefix.lower().replace(" ", "_").replace(":", "")
    plot_filename = f"meter_{safe_meter_id}_{filename_suffix}.png"
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_dir / plot_filename)
    plt.close()
    logger.debug(f"Saved plot: {output_dir / plot_filename}")


def evaluate_model_on_kaggle():
    from src.xgboost.data_preprocessing import preprocess_data_building
    from src.xgboost.train_pooled import (
        BUILDING_A_DATA,
        BUILDING_B_DATA,
        BUILDING_C_DATA,
        BUILDING_D_DATA,
    )

    df_a_raw, df_a_with_data = preprocess_data_building(BUILDING_A_DATA)
    df_b_raw, df_b_with_data = preprocess_data_building(BUILDING_B_DATA)
    df_c_raw, df_c_with_data = preprocess_data_building(BUILDING_C_DATA)
    df_d_raw, df_d_with_data = preprocess_data_building(BUILDING_D_DATA)

    def process_df_for_nhits(df: pd.DataFrame, building_id: str):
        """Process DataFrame to match NHITS input requirements."""
        df = df.rename(
            columns={
                "temperature": "airTemperature",
                "dewpoint_temp_daily": "dewTemperature",
                "wind_speed": "windSpeed",
                "total_cooling_load": "y",
            }
        )
        df.index.name = "ds"  # Set index name to 'ds' for NHITS
        df = df.reset_index()

        df["unique_id"] = building_id
        df = df[
            ["unique_id", "ds", "airTemperature", "windSpeed", "y"]  # "dewTemperature"
        ]
        return df

    df_a = process_df_for_nhits(df_a_raw, "building_a")
    print(f"df_a dtypes: {df_a.dtypes}")
    df_b = process_df_for_nhits(df_b_raw, "building_b")
    df_c = process_df_for_nhits(df_c_raw, "building_c")
    df_d = process_df_for_nhits(df_d_raw, "building_d")

    # split df_a into df and futr_df
    # df_a_past = df_a[df_a["ds"] < "2025-01-01 00:00:00"]
    # df_a_futr = df_a[df_a["ds"] >= "2025-01-01 00:00:00"]
    df_a_past = df_a[df_a["ds"] < "2024-11-01"]
    df_a_futr = df_a[df_a["ds"] >= "2024-11-01"]
    df_a_futr = df_a_futr[df_a_futr["ds"] <= "2024-12-01"]

    # forward fill any nan y values in df_a_past
    df_a_past["y"] = df_a_past["y"].ffill()

    # load csv pandas
    static_df_ref = pd.read_csv(
        Config.NHITS_BDGP2_STATIC_DF_CSV_PATH, nrows=0, index_col=0
    )

    # TODO fix this column not saving
    static_df_ref["unique_id"] = 0

    static_df = pd.DataFrame(
        [
            {
                "unique_id": "building_a",
                "office": 1,
            },
            {
                "unique_id": "building_b",
                "office": 1,
            },
            {
                "unique_id": "building_c",
                "office": 1,
            },
            {
                "unique_id": "building_d",
                "office": 1,
            },
        ]
    )

    static_df.reset_index(drop=True, inplace=True)  # Reset index to avoid issues

    static_df = static_df.reindex(
        columns=static_df_ref.columns,  # Ensure static_df has the same columns as static_df_ref
        fill_value=0,  # Fill missing columns with 0
    )

    print(f"static_df:\n{static_df.head()}")

    # load model from file
    nf_model = NeuralForecast.load(Config.LSTM_BDGP2_MODEL_SAVE_PATH.__str__())

    eval_df_A, mae_A = evaluate_model_on_set(
        nf_model=nf_model,
        static_df=static_df,
        ground_truth_df=df_a_futr,  # e.g. test_df or generalization_test_df
        set_name="Building A Future",
        history_df=df_a_past,  # e.g. generalization_train_df
    )

    if not eval_df_A.empty:
        plot_forecasts_for_meter(
            history_data=df_a_past,
            eval_data=eval_df_A,
            meter_id="building_a",
            output_dir=Config.LSTM_BDGP2_RESULTS_DIR / "building_a",
            plot_title_prefix="Building A Forecast",
        )


if __name__ == "__main__":
    pass
