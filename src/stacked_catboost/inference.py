import logging
import numpy as np
import pandas as pd
from src.config import Config
from src.stacked_catboost.feature_engineering import engineer_features, get_feature_sets

logger = logging.getLogger(__name__)


def fill_missing_data_walk_forward(
    model_stage1,
    model_stage2,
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
    Returns the completely filled dataframe and a dataframe with only the filled points.
    """
    logger.info(
        f"Starting walk-forward data filling for building {building_id} up to {historical_end_date}."
    )

    # Work on a copy to avoid modifying the original dataframe
    filled_df = pre_eng_building_df.copy()
    filled_points_list = []

    if timestamp_to_look_from is None or timestamp_to_look_from > filled_df.index.max():
        # If no specific timestamp is provided, use the start of the dataframe
        timestamp_to_look_from = filled_df.index.min()

    # Identify timestamps with missing target values within the historical period
    historical_df = filled_df.loc[timestamp_to_look_from:historical_end_date]
    missing_timestamps = historical_df[historical_df[Config.TARGET_COL].isnull()].index

    if missing_timestamps.empty:
        logger.info(f"No missing data to fill for building {building_id}.")
        return filled_df, pd.DataFrame()

    logger.info(
        f"Found {len(missing_timestamps)} missing timestamps to fill for building {building_id}."
    )

    missing_timestamps = missing_timestamps.sort_values()
    
    time_features, exo_features = get_feature_sets(feature_columns)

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

        # Stage 1 prediction
        X_time = X_pred[time_features]
        pred_stage1 = model_stage1.predict(X_time)

        # Stage 2 prediction
        X_exo = X_pred[exo_features]
        pred_stage2 = model_stage2.predict(X_exo)

        # Final prediction
        final_prediction = pred_stage1 + pred_stage2
        prediction_value = final_prediction[0]

        # make sure prediction_value is clipped to 0
        prediction_value = max(prediction_value, 0)

        # Fill the missing value in our working dataframe
        filled_df.loc[timestamp_to_fill, Config.TARGET_COL] = prediction_value
        filled_points_list.append(
            {
                "prediction_time": timestamp_to_fill,
                "predicted_load": prediction_value,
            }
        )
        logger.debug(
            f"Filled {timestamp_to_fill} with predicted value: {prediction_value}"
        )

    logger.info(f"Finished filling missing data for building {building_id}.")
    filled_points_df = pd.DataFrame(filled_points_list).set_index("prediction_time")

    return filled_df, filled_points_df


def predict_walk_forward(
    model_stage1,
    model_stage2,
    filled_df: pd.DataFrame,
    raw_building_df: pd.DataFrame,
    n_periods: int,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    pre_eng_feature_columns: list,
    df_eng_dtypes: pd.Series,
):
    """
    Perform walk-forward prediction for the stacked CatBoost model.
    """
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods."
    )

    # History is all data up to the specified end date.
    history_df = filled_df.loc[:historical_end_date].copy()

    predictions_list = []
    
    time_features, exo_features = get_feature_sets(feature_columns)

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
                col in raw_building_df.columns
                and current_prediction_timestamp in raw_building_df.index
                and not pd.isna(raw_building_df.at[current_prediction_timestamp, col])
            ):
                new_row.loc[current_prediction_timestamp, col] = raw_building_df.loc[
                    current_prediction_timestamp, col
                ]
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

        # Stage 1 prediction
        X_time = X_pred[time_features]
        pred_stage1 = model_stage1.predict(X_time)

        # Stage 2 prediction
        X_exo = X_pred[exo_features]
        pred_stage2 = model_stage2.predict(X_exo)

        # Final prediction
        final_prediction = pred_stage1 + pred_stage2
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

    logger.info(f"Finished walk-forward prediction for building {building_id}.")
    return predictions_list
