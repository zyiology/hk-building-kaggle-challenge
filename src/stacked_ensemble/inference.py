import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
import matplotlib.pyplot as plt

from ..config import Config
from .feature_engineering import engineer_features, get_feature_sets

logger = logging.getLogger(__name__)


def _get_single_prediction(
    X_pred, models_s1, models_s2, time_features, weather_features
):
    """Generates a single two-stage prediction for a given feature row."""
    # Ensure feature sets are valid for the given dataframe
    time_features = [f for f in time_features if f in X_pred.columns]
    weather_features = [f for f in weather_features if f in X_pred.columns]

    # --- Stage 1 Prediction ---
    X_pred_s1 = X_pred[time_features]
    meta_features_s1 = pd.DataFrame(index=X_pred.index)
    for name, (model, _, _) in models_s1["tree_models"].items():
        if name == "xgboost":
            dpred = xgb.DMatrix(X_pred_s1, enable_categorical=True)
            meta_features_s1[name] = model.predict(dpred)
        else:
            meta_features_s1[name] = model.predict(X_pred_s1)
    prediction_s1 = models_s1["ridge_model"].predict(meta_features_s1)[0]

    # --- Stage 2 Prediction ---
    X_pred_s2 = X_pred[weather_features]
    meta_features_s2 = pd.DataFrame(index=X_pred.index)
    for name, (model, _, _) in models_s2["tree_models"].items():
        if name == "xgboost":
            dpred = xgb.DMatrix(X_pred_s2, enable_categorical=True)
            meta_features_s2[name] = model.predict(dpred)
        else:
            meta_features_s2[name] = model.predict(X_pred_s2)
    prediction_s2 = models_s2["ridge_model"].predict(meta_features_s2)[0]

    # --- Final Prediction ---
    final_prediction = prediction_s1 + prediction_s2
    return max(0, final_prediction)  # Clip at zero


def fill_missing_data_walk_forward_stacked(
    models_s1,
    models_s2,
    pre_eng_building_df: pd.DataFrame,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    df_eng_dtypes: pd.Series,
    timestamp_to_look_from: pd.Timestamp | None = None,
):
    """Fills missing data using the two-stage stacked ensemble."""
    logger.info(f"Starting stacked walk-forward data filling for {building_id}.")
    filled_df = pre_eng_building_df.copy()
    filled_points_list = []

    time_features, weather_features = get_feature_sets(feature_columns)

    start_ts = timestamp_to_look_from or filled_df.index.min()
    historical_df = filled_df.loc[start_ts:historical_end_date]
    missing_timestamps = historical_df[historical_df[Config.TARGET_COL].isnull()].index

    if missing_timestamps.empty:
        logger.info(f"No missing data to fill for {building_id}.")
        return filled_df, pd.DataFrame()

    logger.info(f"Found {len(missing_timestamps)} missing timestamps to fill.")

    for ts in missing_timestamps.sort_values():
        history_up_to_gap = filled_df.loc[: ts - pd.Timedelta(hours=1)]
        row_to_predict = filled_df.loc[[ts]].copy()
        row_to_predict[Config.TARGET_COL] = np.nan
        history_plus_row = pd.concat([history_up_to_gap, row_to_predict])

        features_all = engineer_features(
            history_plus_row.copy(),
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=True,
        )
        X_pred = features_all.iloc[[-1]].drop(Config.TARGET_COL, errors="ignore")

        # # Align dtypes and columns
        # for col, dtype in df_eng_dtypes.items():
        #     if col in X_pred.columns:
        #         if str(dtype) == "category":
        #             X_pred[col] = pd.Categorical(
        #                 X_pred[col], categories=dtype.categories
        #             )
        #         else:
        #             X_pred[col] = X_pred[col].astype(dtype)
        # X_pred = X_pred.reindex(columns=feature_columns, fill_value=0)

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

        prediction_value = _get_single_prediction(
            X_pred, models_s1, models_s2, time_features, weather_features
        )

        filled_df.loc[ts, Config.TARGET_COL] = prediction_value
        filled_points_list.append(
            {"prediction_time": ts, "predicted_load": prediction_value}
        )

    filled_points_df = pd.DataFrame(filled_points_list).set_index("prediction_time")
    return filled_df, filled_points_df


def predict_walk_forward_stacked_ensemble(
    models_s1,
    models_s2,
    filled_df: pd.DataFrame,
    raw_building_df: pd.DataFrame,
    n_periods: int,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    df_eng_dtypes: pd.Series,
):
    """Performs walk-forward prediction using the two-stage stacked ensemble."""
    logger.info(f"Starting stacked walk-forward prediction for {building_id}.")
    history_df = filled_df.loc[:historical_end_date].copy()
    predictions_list = []

    time_features, weather_features = get_feature_sets(feature_columns)
    pre_eng_feature_columns = raw_building_df.columns.drop(
        Config.TARGET_COL, errors="ignore"
    ).tolist()

    for i in range(n_periods):
        if n_periods > 10 and i % (n_periods // 10) == 0:
            logger.info(f"Prediction {i + 1}/{n_periods} for {building_id}.")

        current_ts = historical_end_date + pd.Timedelta(hours=i + 1)
        new_row = pd.DataFrame(index=[current_ts], columns=history_df.columns)
        new_row[Config.TARGET_COL] = np.nan
        new_row[Config.BUILDING_ID_COL] = building_id

        # Fill exogenous features
        for col in pre_eng_feature_columns:
            if col in raw_building_df.columns and current_ts in raw_building_df.index:
                new_row.loc[current_ts, col] = raw_building_df.at[current_ts, col]

        # Align dtypes
        # for col, dtype in history_df.dtypes.items():
        #     if col in new_row.columns:
        #         if str(dtype) == "category":
        #             new_row[col] = pd.Categorical(
        #                 new_row[col], categories=dtype.categories
        #             )
        #         else:
        #             new_row[col] = new_row[col].astype(dtype)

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

        history_plus_new = pd.concat([history_df, new_row])
        features_all = engineer_features(
            history_plus_new.copy(),
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=True,
        )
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

        prediction_value = _get_single_prediction(
            X_pred, models_s1, models_s2, time_features, weather_features
        )

        predictions_list.append(
            {
                "building_id": building_id,
                "prediction_time": current_ts,
                "predicted_load": float(prediction_value),
            }
        )

        new_row[Config.TARGET_COL] = prediction_value
        history_df = pd.concat([history_df, new_row])

    logger.info(f"Finished stacked walk-forward prediction for {building_id}.")
    return predictions_list
