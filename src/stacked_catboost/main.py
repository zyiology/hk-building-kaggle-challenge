import logging
import joblib

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.ensemble.load_kaggle_data import (
    load_all_building_dfs,
)
from src.stacked_catboost.feature_engineering import engineer_features
from src.stacked_catboost.model_training import train_stacked_catboost
from src.stacked_catboost.inference import (
    fill_missing_data_walk_forward,
    predict_walk_forward,
)
from src.stacked_catboost.file_utils import save_models, save_submission_csv
from src.stacked_catboost.diagnostics import (
    plot_feature_importance,
    analyze_shap_values,
    plot_residuals,
)
from src.config import Config


logger = logging.getLogger(__name__)


def main(use_cached_ab: bool = False, quick_train: bool = True):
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

    Config.STACKED_CATBOOST_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    building_dfs = load_all_building_dfs()

    raw_building_dfs: dict[str, pd.DataFrame] = {}
    for building_id, df in building_dfs.items():
        raw_building_dfs[building_id] = df.copy()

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
        ].replace(
            0, np.nan
        )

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
        ].replace(
            0, np.nan
        )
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

    ab_pooled_df[Config.BUILDING_ID_COL] = ab_pooled_df[
        Config.BUILDING_ID_COL
    ].astype("category")
    ab_pooled_df = ab_pooled_df.dropna()
    X_ab = ab_pooled_df.drop(columns=["y"])
    y_ab = ab_pooled_df["y"]

    if use_cached_ab:
        logger.info("Skipping training on pooled A+B...")
        model_stage1_ab = joblib.load(
            Config.STACKED_CATBOOST_RESULTS_DIR / "catboost_model_stage1_ab.joblib"
        )
        model_stage2_ab = joblib.load(
            Config.STACKED_CATBOOST_RESULTS_DIR / "catboost_model_stage2_ab.joblib"
        )

    else:
        logger.info("Training initial models on A+B...")
        model_stage1_ab, model_stage2_ab, diag_data_ab = train_stacked_catboost(
            X_ab, y_ab, quick_train=quick_train, id="ab"
        )
        # --- Diagnostics for A+B ---
        logger.info("--- Running Diagnostics for A+B ---")
        plot_feature_importance(
            model_stage1_ab, "CatBoost_Stage1", diag_data_ab["time_features"], id="ab"
        )
        plot_feature_importance(
            model_stage2_ab, "CatBoost_Stage2", diag_data_ab["exo_features"], id="ab"
        )
        analyze_shap_values(
            model_stage1_ab,
            "CatBoost_Stage1",
            diag_data_ab["X_time"],
            diag_data_ab["time_features"],
            id="ab",
        )
        analyze_shap_values(
            model_stage2_ab,
            "CatBoost_Stage2",
            diag_data_ab["X_exo"],
            diag_data_ab["exo_features"],
            id="ab",
        )
        if diag_data_ab["building_ids"] is not None:
            total_preds = model_stage1_ab.predict(
                diag_data_ab["X_time"]
            ) + model_stage2_ab.predict(diag_data_ab["X_exo"])
            plot_residuals(
                diag_data_ab["y"],
                total_preds,
                "StackedCatBoost",
                diag_data_ab["building_ids"],
            )

    # --- Transfer Learning for C and D ---
    for building_id in ["C", "D"]:
        logger.info(f"--- Starting transfer learning for Building {building_id} ---")
        df_eng = building_df_eng[building_id].dropna()
        X_new = df_eng.drop(columns=["y"])
        y_new = df_eng["y"]
        y_new.name = "y_new"

        (
            model_stage1_new,
            model_stage2_new,
            diag_data_new,
        ) = train_stacked_catboost(
            X_new,
            y_new,
            quick_train=quick_train,
            id=building_id,
            existing_model_stage1=model_stage1_ab,
            existing_model_stage2=model_stage2_ab,
        )
        # --- Diagnostics for Transfer Learning ---
        logger.info(f"--- Running Diagnostics for Building {building_id} ---")
        plot_feature_importance(
            model_stage1_new,
            "CatBoost_Stage1",
            diag_data_new["time_features"],
            id=building_id,
        )
        plot_feature_importance(
            model_stage2_new,
            "CatBoost_Stage2",
            diag_data_new["exo_features"],
            id=building_id,
        )
        analyze_shap_values(
            model_stage1_new,
            "CatBoost_Stage1",
            diag_data_new["X_time"],
            diag_data_new["time_features"],
            id=building_id,
        )
        analyze_shap_values(
            model_stage2_new,
            "CatBoost_Stage2",
            diag_data_new["X_exo"],
            diag_data_new["exo_features"],
            id=building_id,
        )
        if diag_data_new["building_ids"] is not None:
            total_preds_new = model_stage1_new.predict(
                diag_data_new["X_time"]
            ) + model_stage2_new.predict(diag_data_new["X_exo"])
            plot_residuals(
                diag_data_new["y"],
                total_preds_new,
                "StackedCatBoost",
                diag_data_new["building_ids"],
            )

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

        model_stage1 = joblib.load(
            Config.STACKED_CATBOOST_RESULTS_DIR
            / f"catboost_model_stage1_{model_suffix}.joblib"
        )
        model_stage2 = joblib.load(
            Config.STACKED_CATBOOST_RESULTS_DIR
            / f"catboost_model_stage2_{model_suffix}.joblib"
        )

        # 1. Fill missing historical data
        filled_df, filled_points_df = fill_missing_data_walk_forward(
            model_stage1=model_stage1,
            model_stage2=model_stage2,
            pre_eng_building_df=pre_eng_building_df,
            historical_end_date=HISTORICAL_END_DATES[building_id],
            building_id=building_id,
            feature_columns=X_ab.columns.tolist(),
            pre_eng_feature_columns=pre_eng_building_df.columns.drop(
                Config.TARGET_COL, errors="ignore"
            ).tolist(),
            df_eng_dtypes=X_ab.dtypes,
            timestamp_to_look_from=HISTORICAL_END_DATES[building_id]
            - pd.Timedelta(days=30),
        )

        # 2. Predict the future
        predictions = predict_walk_forward(
            model_stage1=model_stage1,
            model_stage2=model_stage2,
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
        )
        all_predictions.extend(predictions)

        # Store data for plotting
        predictions_df_for_plot = pd.DataFrame(predictions).set_index(
            "prediction_time"
        )
        plot_data[building_id] = {
            "historical": historical_data,
            "filled": filled_points_df,
            "predicted": predictions_df_for_plot,
        }

    # Save predictions
    predictions_df = pd.DataFrame(all_predictions)
    save_submission_csv(predictions_df)
    logger.info("Stacked Catboost training and prediction complete.")

    # --- Plotting ---
    logger.info("Generating plots...")
    plot_dir = Config.STACKED_CATBOOST_RESULTS_DIR / "figures"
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
