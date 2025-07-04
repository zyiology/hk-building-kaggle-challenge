import logging
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.ensemble.load_kaggle_data import (
    load_all_building_dfs,
    load_timegpt_series_all_buildings,
)
from src.ensemble.feature_engineering import engineer_features
from src.ensemble.model_training import train_tree_models, train_ridge_model
from src.ensemble.inference import (
    fill_missing_data_walk_forward,
    predict_walk_forward_ensemble,
)
from src.ensemble.file_utils import save_models, save_submission_csv
from src.config import Config


logger = logging.getLogger(__name__)


def main(
    use_cached_ab: bool = False, quick_train: bool = True, use_timegpt: bool = False
):
    """Main function to run the training and prediction pipeline."""
    logging.basicConfig(level=logging.INFO)

    # --- Timeframe Definitions ---
    HISTORICAL_END_DATES = {
        "A": pd.Timestamp("2024-12-31 23:00:00"),
        "B": pd.Timestamp("2024-12-31 23:00:00"),
        "C": pd.Timestamp("2024-05-31 23:00:00"),
        "D": pd.Timestamp("2024-05-31 23:00:00"),
    }
    FORECAST_HORIZONS = {
        "A": 30 * 24,
        "B": 30 * 24,
        "C": 30 * 24,
        "D": 30 * 24,
    }

    building_dfs = load_all_building_dfs()

    raw_building_dfs: dict[str, pd.DataFrame] = {}
    for building_id, df in building_dfs.items():
        raw_building_dfs[building_id] = df.copy()

    timegpt_series_dict = load_timegpt_series_all_buildings() if use_timegpt else None

    # some building-specific handling
    if "A" in building_dfs:
        building_a_temp = building_dfs["A"].copy()
        # remove data before February 2024
        logger.info("Filtering Building A data to start from February 2024...")
        building_a_temp = building_a_temp.loc[
            building_a_temp.index >= pd.Timestamp("2024-03-24 00:00:00")
        ]
        # make the 0s after November 2024 NaN
        building_a_temp.loc[
            building_a_temp.index >= pd.Timestamp("2024-11-30 23:59:59"),
            Config.TARGET_COL,
        ] = building_a_temp.loc[
            building_a_temp.index >= pd.Timestamp("2024-11-30 23:59:59"),
            Config.TARGET_COL,
        ].replace(0, np.nan)

        building_dfs["A"] = building_a_temp

    # building B:
    if "B" in building_dfs:
        building_b_temp = building_dfs["B"].copy()
        # remove data after 13 Dec 2024
        logger.info("Setting Building B data after 13 Dec 2024 to NaN...")
        building_b_temp.loc[
            building_b_temp.index > pd.Timestamp("2024-12-13 23:59:59"),
            Config.TARGET_COL,
        ] = building_b_temp.loc[
            building_b_temp.index > pd.Timestamp("2024-12-13 23:59:59"),
            Config.TARGET_COL,
        ].replace(0, np.nan)
        building_dfs["B"] = building_b_temp

    # Engineer features
    building_df_eng: dict[str, pd.DataFrame] = {}
    for building_id, df in building_dfs.items():
        df_eng = engineer_features(
            df,
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=False,
        )
        building_df_eng[building_id] = df_eng

    # Pool A and B for initial training
    ab_pooled_df = pd.concat(
        [building_df_eng["A"], building_df_eng["B"]], ignore_index=False
    )

    # make sure of dtypes of ab_pooled_df match building_df_eng["A"]
    for col in ab_pooled_df.columns:
        if col in building_df_eng["A"].dtypes:
            dtype = building_df_eng["A"].dtypes[col]
            if dtype == "category":
                ab_pooled_df[col] = ab_pooled_df[col].astype("category")
            else:
                if dtype != ab_pooled_df[col].dtype:
                    logger.warning(
                        f"Column {col} dtype mismatch: {ab_pooled_df[col].dtype} vs {dtype}. Converting."
                    )

    ab_pooled_df[Config.BUILDING_ID_COL] = ab_pooled_df[Config.BUILDING_ID_COL].astype(
        "category"
    )
    ab_pooled_df = ab_pooled_df.dropna()
    X_ab = ab_pooled_df.drop(columns=["y"])
    y_ab = ab_pooled_df["y"]

    if use_cached_ab:
        logger.info("Loading cached models for A+B...")
        tree_models_ab = {
            name: joblib.load(Config.ENSEMBLE_RESULTS_DIR / f"{name}_model_ab.joblib")
            for name in ["xgboost", "lightgbm", "catboost"]
        }
        ridge_model_ab = joblib.load(
            Config.ENSEMBLE_RESULTS_DIR / "ridge_model_ab.joblib"
        )
    else:
        logger.info("Training initial models on A+B...")
        tree_models_ab = train_tree_models(X_ab, y_ab, quick_train=quick_train, id="ab")
        ridge_model_ab = train_ridge_model(
            X_ab, y_ab, tree_models_ab, timegpt_series_dict=timegpt_series_dict, id="ab"
        )
        save_models(tree_models_ab, ridge_model_ab, "ab")

    # --- Transfer Learning for C and D ---
    for building_id in ["C", "D"]:
        logger.info(f"--- Starting transfer learning for Building {building_id} ---")
        df_eng = building_df_eng[building_id].dropna()
        X_new = df_eng.drop(columns=["y"])
        y_new = df_eng["y"]
        y_new.name = "y_new"  # To differentiate in train_ridge_model

        # Fine-tune tree models
        fine_tuned_models = train_tree_models(
            X_new,
            y_new,
            existing_models=tree_models_ab,
            quick_train=quick_train,
            id=building_id,
        )

        # Retrain Ridge model
        ridge_model_new = train_ridge_model(
            X_new,
            y_new,
            fine_tuned_models,
            timegpt_series_dict=timegpt_series_dict,
            id=building_id,
        )
        save_models(fine_tuned_models, ridge_model_new, building_id)

    # --- Prediction ---
    all_predictions = []
    plot_data: dict[str, dict[str, pd.DataFrame]] = {}
    for building_id in ["B", "A", "C", "D"]:
        logger.info(f"--- Starting prediction for Building {building_id} ---")
        pre_eng_building_df = building_dfs[building_id]

        # Store original historical data for plotting
        historical_data = pre_eng_building_df.copy()

        if building_id in ["A", "B"]:
            model_suffix = "ab"
        else:
            model_suffix = building_id

        xgboost_model, _, _ = joblib.load(
            Config.ENSEMBLE_RESULTS_DIR / f"xgboost_model_{model_suffix}.joblib"
        )
        lightgbm_model, _, _ = joblib.load(
            Config.ENSEMBLE_RESULTS_DIR / f"lightgbm_model_{model_suffix}.joblib"
        )
        catboost_model, _, _ = joblib.load(
            Config.ENSEMBLE_RESULTS_DIR / f"catboost_model_{model_suffix}.joblib"
        )
        ridge_model = joblib.load(
            Config.ENSEMBLE_RESULTS_DIR / f"ridge_model_{model_suffix}.joblib"
        )

        # 1. Fill missing historical data
        filled_df, filled_points_df, new_timegpt_series = (
            fill_missing_data_walk_forward(
                xgboost_model=xgboost_model,
                lightgbm_model=lightgbm_model,
                catboost_model=catboost_model,
                ridge_model=ridge_model,
                pre_eng_building_df=pre_eng_building_df,
                historical_end_date=HISTORICAL_END_DATES[building_id],
                building_id=building_id,
                feature_columns=X_ab.columns.tolist(),
                pre_eng_feature_columns=pre_eng_building_df.columns.drop(
                    Config.TARGET_COL, errors="ignore"
                ).tolist(),
                df_eng_dtypes=X_ab.dtypes,
                timegpt_series=timegpt_series_dict.get(building_id)
                if timegpt_series_dict is not None
                else None,
                # timestamp_to_look_from=None,  # Look back 30 days for filling
                timestamp_to_look_from=HISTORICAL_END_DATES[building_id]
                - pd.Timedelta(days=30),
            )
        )

        # 2. Predict the future
        predictions = predict_walk_forward_ensemble(
            xgboost_model=xgboost_model,
            lightgbm_model=lightgbm_model,
            catboost_model=catboost_model,
            ridge_model=ridge_model,
            filled_df=filled_df,  # Use the filled dataframe
            raw_building_df=raw_building_dfs[building_id],
            n_periods=FORECAST_HORIZONS[building_id],
            historical_end_date=HISTORICAL_END_DATES[building_id],
            building_id=building_id,
            feature_columns=X_ab.columns.tolist(),
            pre_eng_feature_columns=pre_eng_building_df.columns.drop(
                Config.TARGET_COL, errors="ignore"
            ).tolist(),
            df_eng_dtypes=X_ab.dtypes,
            timegpt_series=new_timegpt_series,
        )
        all_predictions.extend(predictions)

        # Store data for plotting
        predictions_df_for_plot = pd.DataFrame(predictions).set_index("prediction_time")
        plot_data[building_id] = {
            "historical": historical_data,
            "filled": filled_points_df,
            "predicted": predictions_df_for_plot,
        }

    # Save predictions
    predictions_df = pd.DataFrame(all_predictions)
    save_submission_csv(predictions_df)
    logger.info("Ensemble training and prediction complete.")

    # --- Plotting ---
    logger.info("Generating plots...")
    plot_dir = Config.ENSEMBLE_RESULTS_DIR / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for building_id, data in plot_data.items():
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(20, 8))

        # Plot historical data
        ax.scatter(
            data["historical"].index,
            data["historical"][Config.TARGET_COL],
            label="Historical Data",
            color="cornflowerblue",
            s=10,
        )

        # Plot filled data
        if not data["filled"].empty:
            ax.scatter(
                data["filled"].index,
                data["filled"]["predicted_load"],
                label="Filled Data",
                color="orange",
                s=15,
                zorder=3,
            )

        # Plot predicted data
        ax.scatter(
            data["predicted"].index,
            data["predicted"]["predicted_load"],
            label="Predicted Data",
            color="crimson",
            s=10,
            zorder=3,
        )

        # Combine historical, filled, and predicted into a continuous timeseries and plot as a line
        if data["filled"].empty:
            combined_series = pd.concat(
                [
                    data["historical"][Config.TARGET_COL],
                    data["predicted"]["predicted_load"],
                ]
            ).sort_index()
        else:
            combined_series = pd.concat(
                [
                    data["historical"][Config.TARGET_COL],
                    data["filled"]["predicted_load"],
                    data["predicted"]["predicted_load"],
                ]
            ).sort_index()
        ax.plot(
            combined_series.index,
            combined_series.values,  # type: ignore
            label="Continuous Load",
            color="black",
            linewidth=1,
        )

        ax.set_title(f"Building {building_id}: Historical and Predicted Cooling Load")
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Cooling Load")
        ax.legend()
        ax.grid(True, which="both", linestyle="--", linewidth=0.5)

        # Zoom in on the prediction period for better visibility
        plot_start_date = data["predicted"].index.min() - pd.Timedelta(days=60)
        ax.set_xlim(left=plot_start_date)

        plot_path = plot_dir / f"building_{building_id}_predictions.png"
        plt.savefig(plot_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        logger.info(f"Saved plot for building {building_id} to {plot_path}")


if __name__ == "__main__":
    main()
