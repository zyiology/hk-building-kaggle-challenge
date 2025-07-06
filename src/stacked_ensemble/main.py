import logging
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from src.stacked_ensemble.load_kaggle_data import load_all_building_dfs
from src.stacked_ensemble.feature_engineering import engineer_features
from src.stacked_ensemble.model_training import train_stacked_ensemble
from src.stacked_ensemble.inference import (
    fill_missing_data_walk_forward_stacked,
    predict_walk_forward_stacked_ensemble,
)
from src.stacked_ensemble.file_utils import save_submission_csv
from src.config import Config

logger = logging.getLogger(__name__)


def save_stacked_models(models, id_suffix):
    """Saves all models from a stacked ensemble training run."""
    for stage, stage_models in models.items():
        for model_type, model_obj in stage_models.items():
            if model_type == "tree_models":
                for name, (model, _, _) in model_obj.items():
                    path = (
                        Config.STACKED_ENSEMBLE_RESULTS_DIR
                        / f"{name}_{stage}_{id_suffix}.joblib"
                    )
                    joblib.dump(model, path)
            else:  # ridge_model
                path = (
                    Config.STACKED_ENSEMBLE_RESULTS_DIR
                    / f"{model_type}_{stage}_{id_suffix}.joblib"
                )
                joblib.dump(model_obj, path)
    logger.info(f"All stacked models for ID '{id_suffix}' saved.")


def load_stacked_models(id_suffix):
    """Loads all models for a stacked ensemble prediction run."""
    models = {"stage1": {"tree_models": {}}, "stage2": {"tree_models": {}}}
    tree_model_names = ["xgboost", "lightgbm", "catboost"]
    for stage in ["stage1", "stage2"]:
        for name in tree_model_names:
            path = Config.STACKED_ENSEMBLE_RESULTS_DIR / f"{name}_{stage}_{id_suffix}.joblib"
            # Store the model itself, with placeholders for params and rounds
            models[stage]["tree_models"][name] = (joblib.load(path), None, None)
        ridge_path = Config.STACKED_ENSEMBLE_RESULTS_DIR / f"ridge_model_{stage}_{id_suffix}.joblib"
        models[stage]["ridge_model"] = joblib.load(ridge_path)
    logger.info(f"All stacked models for ID '{id_suffix}' loaded.")
    return models


def main(use_cached_ab: bool = False, quick_train: bool = True):
    """Main function to run the stacked ensemble training and prediction pipeline."""
    logging.basicConfig(level=logging.INFO)

    HISTORICAL_END_DATES = {
        "A": pd.Timestamp("2024-12-31 23:00:00"),
        "B": pd.Timestamp("2024-12-31 23:00:00"),
        "C": pd.Timestamp("2024-05-31 23:00:00"),
        "D": pd.Timestamp("2024-05-31 23:00:00"),
    }
    FORECAST_HORIZONS = {"A": 30 * 24, "B": 30 * 24, "C": 30 * 24, "D": 30 * 24}

    Config.STACKED_ENSEMBLE_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    building_dfs = load_all_building_dfs()
    raw_building_dfs = {bid: df.copy() for bid, df in building_dfs.items()}

    # --- Data Preprocessing ---
    # (Identical to the original scripts)
    if "A" in building_dfs:
        building_a_temp = building_dfs["A"].copy()
        building_a_temp = building_a_temp.loc[building_a_temp.index >= pd.Timestamp("2024-03-24 00:00:00")]
        building_a_temp.loc[building_a_temp.index >= pd.Timestamp("2024-11-30 23:59:59"), Config.TARGET_COL] = np.nan
        building_dfs["A"] = building_a_temp

    if "B" in building_dfs:
        building_b_temp = building_dfs["B"].copy()
        building_b_temp.loc[building_b_temp.index > pd.Timestamp("2024-12-13 23:59:59"), Config.TARGET_COL] = np.nan
        building_dfs["B"] = building_b_temp

    building_df_eng = {
        bid: engineer_features(df, Config.WEATHER_COLUMN_MAPPING)
        for bid, df in building_dfs.items()
    }

    ab_pooled_df = pd.concat([building_df_eng["A"], building_df_eng["B"]]).dropna()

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
    X_ab = ab_pooled_df.drop(columns=["y"])
    y_ab = ab_pooled_df["y"]

    # --- Initial Training (A+B) ---
    if use_cached_ab:
        logger.info("Loading cached models for A+B...")
        models_ab = load_stacked_models("ab")
    else:
        logger.info("Training initial stacked ensemble on A+B...")
        models_ab = train_stacked_ensemble(X_ab, y_ab, quick_train=quick_train, id="ab")
        save_stacked_models(models_ab, "ab")

    # --- Transfer Learning (C & D) ---
    for building_id in ["C", "D"]:
        logger.info(f"--- Starting transfer learning for Building {building_id} ---")
        df_eng = building_df_eng[building_id].dropna()
        X_new = df_eng.drop(columns=["y"])
        y_new = df_eng["y"]
        y_new.name = "y_new"

        models_new = train_stacked_ensemble(
            X_new,
            y_new,
            quick_train=quick_train,
            id=building_id,
            existing_models_stage1=models_ab["stage1"]["tree_models"],
            existing_models_stage2=models_ab["stage2"]["tree_models"],
        )
        save_stacked_models(models_new, building_id)

    # --- Prediction ---
    all_predictions = []
    plot_data = {}
    for building_id in ["A", "B", "C", "D"]:
        logger.info(f"--- Starting prediction for Building {building_id} ---")
        pre_eng_building_df = building_dfs[building_id]
        historical_data = pre_eng_building_df.copy()

        model_suffix = "ab" if building_id in ["A", "B"] else building_id
        models_s1 = load_stacked_models(model_suffix)["stage1"]
        models_s2 = load_stacked_models(model_suffix)["stage2"]

        filled_df, filled_points_df = fill_missing_data_walk_forward_stacked(
            models_s1=models_s1,
            models_s2=models_s2,
            pre_eng_building_df=pre_eng_building_df,
            historical_end_date=HISTORICAL_END_DATES[building_id],
            building_id=building_id,
            feature_columns=X_ab.columns.tolist(),
            df_eng_dtypes=X_ab.dtypes,
            timestamp_to_look_from=HISTORICAL_END_DATES[building_id] - pd.Timedelta(days=30),
        )

        predictions = predict_walk_forward_stacked_ensemble(
            models_s1=models_s1,
            models_s2=models_s2,
            filled_df=filled_df,
            raw_building_df=raw_building_dfs[building_id],
            n_periods=FORECAST_HORIZONS[building_id],
            historical_end_date=HISTORICAL_END_DATES[building_id],
            building_id=building_id,
            feature_columns=X_ab.columns.tolist(),
            df_eng_dtypes=X_ab.dtypes,
        )
        all_predictions.extend(predictions)

        predictions_df_for_plot = pd.DataFrame(predictions).set_index("prediction_time")
        plot_data[building_id] = {
            "historical": historical_data,
            "filled": filled_points_df,
            "predicted": predictions_df_for_plot,
        }

    # --- Save & Plot ---
    predictions_df = pd.DataFrame(all_predictions)
    save_submission_csv(predictions_df)
    logger.info("Stacked ensemble training and prediction complete.")

    plot_dir = Config.STACKED_ENSEMBLE_RESULTS_DIR / "figures"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for building_id, data in plot_data.items():
        plt.style.use("seaborn-v0_8-whitegrid")
        fig, ax = plt.subplots(figsize=(20, 8))
        ax.scatter(data["historical"].index, data["historical"][Config.TARGET_COL], label="Historical", s=10)
        if not data["filled"].empty:
            ax.scatter(data["filled"].index, data["filled"]["predicted_load"], label="Filled", color="orange", s=15, zorder=3)
        ax.scatter(data["predicted"].index, data["predicted"]["predicted_load"], label="Predicted", color="crimson", s=10, zorder=3)
        
        ax.set_title(f"Building {building_id}: Stacked Ensemble Forecast")
        ax.legend()
        plot_path = plot_dir / f"building_{building_id}_stacked_ensemble_preds.png"
        plt.savefig(plot_path, dpi=300)
        plt.close(fig)
        logger.info(f"Saved plot for {building_id} to {plot_path}")


if __name__ == "__main__":
    main()