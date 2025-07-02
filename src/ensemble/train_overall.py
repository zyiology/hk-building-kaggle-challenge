from src.ensemble.load_kaggle_data import load_all_building_dfs
from src.ensemble.feature_engineering import engineer_features
from src.ensemble.train_model import tune_and_train, train_model_cv
from src.ensemble.ridge import train_ridge

from src.config import Config
import pandas as pd
import numpy as np
import logging
import joblib
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor
from pathlib import Path
import matplotlib.pyplot as plt
from datetime import datetime

logger = logging.getLogger(__name__)


def train_tree_models(X, y, existing_models=None):
    """Train or fine-tune XGBoost, LightGBM, and CatBoost models."""
    logger.info("Training tree-based models...")

    # Model configurations
    model_configs = {
        "xgboost": {
            "param_grid": {
                "max_depth": [6],
                "eta": [0.05],
                "subsample": [0.7],
                "colsample_bytree": [0.7],
                "alpha": [0.0],
            },
            "default_params": {
                "objective": "reg:squarederror",
                "eval_metric": "rmse",
                "seed": Config.RANDOM_SEED,
                "tree_method": "hist",
            },
            "num_boost_round_default": 1000,
        },
        "lightgbm": {
            "param_grid": {
                "num_leaves": [60],
                "learning_rate": [0.05],
                "feature_fraction": [0.8],
                "bagging_fraction": [0.8],
                "bagging_freq": [1],
            },
            "default_params": {
                "objective": "regression_l1",
                "metric": "rmse",
                "seed": Config.RANDOM_SEED,
                "n_jobs": -1,
                "verbose": -1,
            },
            "num_boost_round_default": 2000,
        },
        "catboost": {
            "param_grid": {
                "depth": [6],
                "learning_rate": [0.05],
                "l2_leaf_reg": [1],
                "subsample": [0.8],
            },
            "default_params": {
                "loss_function": "RMSE",
                "eval_metric": "RMSE",
                "random_seed": Config.RANDOM_SEED,
                "verbose": 0,
                "allow_writing_files": False,
            },
            "num_boost_round_default": 2000,
        },
    }

    trained_models = {}
    for name, config in model_configs.items():
        existing_model = None
        run_hyperparameter_tuning = True
        cv_strategy = "grouped"
        if existing_models:
            logger.info(f"Fine-tuning {name} model...")
            existing_model, params, _ = existing_models[name]
            config["param_grid"] = {k: [v] for k, v in params.items()}
            run_hyperparameter_tuning = False
            cv_strategy = "timeseries"
        else:
            logger.info(f"Training {name} model from scratch...")

        model, final_params, best_rounds = tune_and_train(
            X,
            y,
            model_type=name,
            param_grid=config["param_grid"],
            default_params=config["default_params"],
            run_hyperparameter_tuning=run_hyperparameter_tuning,
            cv_strategy=cv_strategy,
            n_splits=5,
            num_boost_round_default=config["num_boost_round_default"],
            existing_model=existing_model,
        )
        trained_models[name] = (model, final_params, best_rounds)

    return trained_models


def train_ridge_model(X, y, tree_models):
    """Train a Ridge regression model as a meta-learner."""
    logger.info("Training Ridge Regression model...")

    # Sort X and y to ensure order is consistent for numpy assignment
    X = X.sort_index()
    y = y.sort_index()

    # Get OOF predictions
    oof_preds = {}
    for name, (model, params, best_rounds) in tree_models.items():
        preds, _ = train_model_cv(
            X,
            y,
            model_type=name,
            params=params,
            num_boost_round=best_rounds,
            early_stopping_rounds=50,
            cv_strategy="grouped" if y.name != "y_new" else "timeseries",
            n_splits=5,
            plot_oof=False,
        )
        oof_preds[name] = preds

    # Create meta-training set
    Xy_meta_train = pd.DataFrame(oof_preds)
    # Use .to_numpy() to assign based on order, bypassing index alignment issues
    Xy_meta_train["y"] = y.to_numpy()
    Xy_meta_train[Config.BUILDING_ID_COL] = X[Config.BUILDING_ID_COL].to_numpy()

    Xy_meta_train = Xy_meta_train.dropna()

    # plot Xy_meta_train, separate plot for each building_id
    logger.info("Plotting meta-training set OOF predictions against actuals...")
    unique_buildings = Xy_meta_train[Config.BUILDING_ID_COL].unique()

    for building in unique_buildings:
        building_df = Xy_meta_train[
            Xy_meta_train[Config.BUILDING_ID_COL] == building
        ].sort_index()

        plt.figure(figsize=(18, 8))
        plt.plot(
            building_df.index,
            building_df["y"],
            label="Actual Values",
            alpha=0.8,
            color="black",
        )
        for model_name in tree_models.keys():
            plt.plot(
                building_df.index,
                building_df[model_name],
                label=f"{model_name} OOF Preds",
                linestyle="--",
                alpha=0.7,
            )
        plt.title(f"Meta-Learner OOF Training Data for Building: {building}")
        plt.xlabel("Timestamp")
        plt.ylabel("Cooling Load")
        plt.legend()
        plt.grid(True, which="both", linestyle="--", linewidth=0.5)
        plt.tight_layout()
        plt.show()

    X_meta_train = Xy_meta_train.drop(columns=["y", Config.BUILDING_ID_COL])
    y_meta_train = Xy_meta_train["y"]

    # Train Ridge model
    ridge_default_params = {"fit_intercept": True}
    ridge_model = train_ridge(X_meta_train, y_meta_train, ridge_default_params)

    return ridge_model


def save_models(models, ridge_model, building_id):
    """Save trained models to disk."""
    logger.info(f"Saving models for building {building_id}...")
    for name, model_tuple in models.items():
        joblib.dump(model_tuple, f"{name}_model_{building_id}.joblib")
    joblib.dump(ridge_model, f"ridge_model_{building_id}.joblib")
    logger.info("Models saved successfully.")


def fill_missing_data_walk_forward(
    xgboost_model,
    lightgbm_model,
    catboost_model,
    ridge_model,
    pre_eng_building_df: pd.DataFrame,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    pre_eng_feature_columns: list,
    df_eng_dtypes: pd.Series,
    timestamp_to_look_from: pd.Timestamp | None = None,
):
    """
    Fills missing target values in the historical data using a walk-forward approach.
    """
    logger.info(
        f"Starting walk-forward data filling for building {building_id} up to {historical_end_date}."
    )

    # Work on a copy to avoid modifying the original dataframe
    filled_df = pre_eng_building_df.copy()

    if timestamp_to_look_from is None or timestamp_to_look_from > filled_df.index.max():
        # If no specific timestamp is provided, use the start of the dataframe
        timestamp_to_look_from = filled_df.index.min()

    # Identify timestamps with missing target values within the historical period
    historical_df = filled_df.loc[timestamp_to_look_from:historical_end_date]
    missing_timestamps = historical_df[historical_df[Config.TARGET_COL].isnull()].index

    if missing_timestamps.empty:
        logger.info(f"No missing data to fill for building {building_id}.")
        return filled_df

    logger.info(
        f"Found {len(missing_timestamps)} missing timestamps to fill for building {building_id}."
    )

    for timestamp_to_fill in missing_timestamps:
        logger.debug(f"Filling value for {timestamp_to_fill}...")

        # The history for prediction is all data up to the point we need to fill
        history_up_to_gap = filled_df.loc[: timestamp_to_fill - pd.Timedelta(hours=1)]

        # The row to predict is the one at the missing timestamp
        row_to_predict = filled_df.loc[[timestamp_to_fill]].copy()
        row_to_predict[Config.TARGET_COL] = np.nan  # Ensure target is NaN

        # Concatenate for feature engineering
        history_plus_row = pd.concat([history_up_to_gap, row_to_predict])

        # Engineer features for the single row
        features_all = engineer_features(
            history_plus_row.copy(),
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=True,
        )

        # Extract the last row (the one to predict)
        X_pred = features_all.iloc[[-1]].drop(Config.TARGET_COL, errors="ignore")

        # Ensure correct dtypes and columns
        for col in X_pred.columns:
            if col in df_eng_dtypes:
                dtype = df_eng_dtypes[col]
                if str(dtype) == "category":
                    categories = (
                        df_eng_dtypes[col].cat.categories
                        if hasattr(df_eng_dtypes[col], "cat")
                        else None
                    )
                    X_pred[col] = pd.Categorical(X_pred[col], categories=categories)
                else:
                    X_pred[col] = X_pred[col].astype(dtype)
        X_pred = X_pred.reindex(columns=feature_columns, fill_value=0)

        # Get base model predictions
        dpred = xgb.DMatrix(X_pred, enable_categorical=True)
        xgboost_preds = xgboost_model.predict(dpred)
        lightgbm_preds = lightgbm_model.predict(X_pred)
        catboost_preds = catboost_model.predict(X_pred)

        # Prepare meta-features for the ridge model
        X_meta_test = pd.DataFrame(
            {
                "xgboost": xgboost_preds,
                "lightgbm": lightgbm_preds,
                "catboost": catboost_preds,
            }
        )

        # Get final prediction from ridge model
        final_prediction = ridge_model.predict(X_meta_test)
        prediction_value = final_prediction[0]

        # Fill the missing value in our working dataframe
        filled_df.loc[timestamp_to_fill, Config.TARGET_COL] = prediction_value
        logger.debug(
            f"Filled {timestamp_to_fill} with predicted value: {prediction_value}"
        )

    logger.info(f"Finished filling missing data for building {building_id}.")
    return filled_df


def predict_walk_forward_ensemble(
    xgboost_model,
    lightgbm_model,
    catboost_model,
    ridge_model,
    pre_eng_building_df: pd.DataFrame,
    n_periods: int,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    pre_eng_feature_columns: list,
    df_eng_dtypes: pd.Series,
):
    """
    Perform walk-forward prediction for an ensemble of models.
    Assumes pre_eng_building_df has no gaps in the target variable up to historical_end_date.
    """
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods."
    )

    # History is all data up to the specified end date.
    history_df = pre_eng_building_df.loc[:historical_end_date].copy()

    predictions_list = []
    indiv_model_preds = []

    for i in range(n_periods):
        if n_periods > 10 and i % (n_periods // 10) == 0:
            logger.info(
                f"Processing prediction {i + 1}/{n_periods} for building {building_id}."
            )

        current_prediction_timestamp = historical_end_date + pd.Timedelta(hours=i + 1)

        # Prepare a new row for the prediction timestamp
        new_row = pd.DataFrame(
            index=[current_prediction_timestamp], columns=history_df.columns
        )
        new_row[Config.TARGET_COL] = np.nan
        new_row[Config.BUILDING_ID_COL] = building_id

        # Fill exogenous features from the original dataframe if available
        for col in pre_eng_feature_columns:
            if (
                col in pre_eng_building_df.columns
                and current_prediction_timestamp in pre_eng_building_df.index
                and not pd.isna(
                    pre_eng_building_df.at[current_prediction_timestamp, col]
                )
            ):
                new_row.loc[current_prediction_timestamp, col] = (
                    pre_eng_building_df.loc[current_prediction_timestamp, col]
                )
            elif col != Config.BUILDING_ID_COL:
                logger.warning(
                    f"Could not find exogenous data for column {col} at timestamp {current_prediction_timestamp}."
                )

        # Ensure that new_row dtypes match history_df dtypes
        for col in new_row.columns:
            if col in history_df.columns:
                dtype = history_df[col].dtype
                if str(dtype) == "category":
                    categories = (
                        history_df[col].cat.categories
                        if hasattr(history_df[col], "cat")
                        else None
                    )
                    new_row[col] = pd.Categorical(new_row[col], categories=categories)
                else:
                    new_row[col] = new_row[col].astype(dtype)

        # Concatenate history and new row for feature engineering
        history_plus_new = pd.concat([history_df, new_row])

        # Engineer features for the last row
        features_all = engineer_features(
            history_plus_new.copy(),
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=True,
        )

        # Extract the last row (the one to predict)
        X_pred = features_all.iloc[[-1]].drop(Config.TARGET_COL, errors="ignore")

        # Ensure X_pred has the same dtypes as df_eng_dtypes
        for col in X_pred.columns:
            if col in df_eng_dtypes:
                dtype = df_eng_dtypes[col]
                if str(dtype) == "category":
                    categories = (
                        df_eng_dtypes[col].cat.categories
                        if hasattr(df_eng_dtypes[col], "cat")
                        else None
                    )
                    X_pred[col] = pd.Categorical(X_pred[col], categories=categories)
                else:
                    X_pred[col] = X_pred[col].astype(dtype)
        X_pred = X_pred.reindex(columns=feature_columns, fill_value=0)

        # Get base model predictions
        dpred = xgb.DMatrix(X_pred, enable_categorical=True)
        xgboost_preds = xgboost_model.predict(dpred)
        lightgbm_preds = lightgbm_model.predict(X_pred)
        catboost_preds = catboost_model.predict(X_pred)

        # Prepare meta-features for the ridge model
        X_meta_test = pd.DataFrame(
            {
                "xgboost": xgboost_preds,
                "lightgbm": lightgbm_preds,
                "catboost": catboost_preds,
            }
        )
        indiv_model_preds.append(X_meta_test)

        # Get final prediction from ridge model
        final_prediction = ridge_model.predict(X_meta_test)
        prediction_value = final_prediction[0]

        predictions_list.append(
            {
                "building_id": building_id,
                "prediction_time": current_prediction_timestamp,
                "predicted_load": float(prediction_value),
            }
        )

        # Update new_row with the prediction value and append to history
        new_row[Config.TARGET_COL] = prediction_value
        history_df = pd.concat([history_df, new_row])

    indiv_model_preds_df = pd.concat(indiv_model_preds, ignore_index=True)
    indiv_model_preds_csv = Path(
        f"results/ensemble/{building_id}_indiv_model_preds.csv"
    )
    indiv_model_preds_csv.parent.mkdir(parents=True, exist_ok=True)
    indiv_model_preds_df.to_csv(indiv_model_preds_csv, index=False)

    logger.info(f"Finished walk-forward prediction for building {building_id}.")
    return predictions_list


def main(use_cached_ab: bool = False):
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

    # Engineer features
    building_df_eng = {}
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
    ab_pooled_df[Config.BUILDING_ID_COL] = ab_pooled_df[Config.BUILDING_ID_COL].astype(
        "category"
    )
    ab_pooled_df = ab_pooled_df.dropna()
    X_ab = ab_pooled_df.drop(columns=["y"])
    y_ab = ab_pooled_df["y"]

    if use_cached_ab:
        logger.info("Loading cached models for A+B...")
        tree_models_ab = {
            name: joblib.load(f"{name}_model_ab.joblib")
            for name in ["xgboost", "lightgbm", "catboost"]
        }
        ridge_model_ab = joblib.load("ridge_model_ab.joblib")
    else:
        logger.info("Training initial models on A+B...")
        tree_models_ab = train_tree_models(X_ab, y_ab)
        ridge_model_ab = train_ridge_model(X_ab, y_ab, tree_models_ab)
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
            X_new, y_new, existing_models=tree_models_ab
        )

        # Retrain Ridge model
        ridge_model_new = train_ridge_model(X_new, y_new, fine_tuned_models)
        save_models(fine_tuned_models, ridge_model_new, building_id)

    # --- Prediction ---
    all_predictions = []
    for building_id in ["A", "B"]:  # "C", "D"
        logger.info(f"--- Starting prediction for Building {building_id} ---")
        pre_eng_building_df = building_dfs[building_id]

        if building_id in ["A", "B"]:
            model_suffix = "ab"
        else:
            model_suffix = building_id

        xgboost_model, _, _ = joblib.load(f"xgboost_model_{model_suffix}.joblib")
        lightgbm_model, _, _ = joblib.load(f"lightgbm_model_{model_suffix}.joblib")
        catboost_model, _, _ = joblib.load(f"catboost_model_{model_suffix}.joblib")
        ridge_model = joblib.load(f"ridge_model_{model_suffix}.joblib")

        # 1. Fill missing historical data
        filled_df = fill_missing_data_walk_forward(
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
            timestamp_to_look_from=HISTORICAL_END_DATES[building_id]
            - pd.Timedelta(hours=24 * 30),  # Look back 30 days for filling
        )

        # 2. Predict the future
        predictions = predict_walk_forward_ensemble(
            xgboost_model=xgboost_model,
            lightgbm_model=lightgbm_model,
            catboost_model=catboost_model,
            ridge_model=ridge_model,
            pre_eng_building_df=filled_df,  # Use the filled dataframe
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

    # Save predictions
    predictions_df = pd.DataFrame(all_predictions)
    save_submission_csv(predictions_df)
    logger.info("Ensemble training and prediction complete.")


def save_submission_csv(predictions_df):
    """Prepare submission CSV from predictions DataFrame."""
    submission_df = predictions_df.copy()

    # building_id needs to follow the format Building{building_id}_{row_index}
    submission_df["building_id"] = (
        "Building"
        + submission_df["building_id"].astype(str)
        + "_"
        + submission_df.index.astype(str)
    )

    # any negative predictions should be set to 0
    submission_df["predicted_load"] = submission_df["predicted_load"].clip(lower=0)
    submission_csv_path = (
        Path("results")
        / "ensemble"
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_submission.csv"
    )
    submission_csv_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(submission_csv_path, index=False)
    logger.info(f"Submission CSV prepared successfully at {submission_csv_path}")


if __name__ == "__main__":
    main()
