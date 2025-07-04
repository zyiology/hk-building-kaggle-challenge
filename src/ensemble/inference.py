import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from pathlib import Path
import nixtla
import matplotlib.pyplot as plt

from src.config import Config
from src.ensemble.feature_engineering import engineer_features

logger = logging.getLogger(__name__)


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
    timegpt_series: pd.Series | None = None,
    plot_filled_df: bool = True,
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
        return filled_df, pd.DataFrame(), timegpt_series

    logger.info(
        f"Found {len(missing_timestamps)} missing timestamps to fill for building {building_id}."
    )

    missing_timestamps = missing_timestamps.sort_values()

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

        # If timegpt_series is provided, add it to the meta-features
        if timegpt_series is not None:
            if timestamp_to_fill not in timegpt_series.index:
                logger.warning(
                    f"TimeGPT prediction not available for {timestamp_to_fill}."
                )
                timegpt_series = update_timegpt_series(timegpt_series, filled_df)
            timegpt_pred = timegpt_series[timestamp_to_fill]
            X_meta_test["timegpt"] = timegpt_pred

        # Get final prediction from ridge model
        final_prediction = ridge_model.predict(X_meta_test)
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

    if plot_filled_df:
        plt.figure(figsize=(12, 6))
        plt.plot(filled_df.index, filled_df[Config.TARGET_COL], label="Filled Data")
        plt.scatter(
            filled_points_df.index,
            filled_points_df["predicted_load"],
            color="red",
            label="Filled Points",
            zorder=5,
            s=2,
        )
        plt.title(f"Filled Data for Building {building_id}")
        plt.xlabel("Timestamp")
        plt.ylabel("Cooling Load")
        plt.legend()
        image_path = (
            Config.ENSEMBLE_RESULTS_DIR / "figures" / f"filled_data_{building_id}.png"
        )
        plt.savefig(image_path)
        plt.close()

    return filled_df, filled_points_df, timegpt_series


def predict_walk_forward_ensemble(
    xgboost_model,
    lightgbm_model,
    catboost_model,
    ridge_model,
    filled_df: pd.DataFrame,
    raw_building_df: pd.DataFrame,
    n_periods: int,
    historical_end_date: pd.Timestamp,
    building_id: str,
    feature_columns: list,
    pre_eng_feature_columns: list,
    df_eng_dtypes: pd.Series,
    timegpt_series: pd.Series | None = None,
    plot_indiv_model_preds: bool = True,
):
    """
    Perform walk-forward prediction for an ensemble of models.
    Assumes pre_eng_building_df has no gaps in the target variable up to historical_end_date.
    """
    logger.info(
        f"Starting walk-forward prediction for building {building_id} for {n_periods} periods."
    )

    # History is all data up to the specified end date.
    history_df = filled_df.loc[:historical_end_date].copy()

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

        if timegpt_series is not None:
            if current_prediction_timestamp not in timegpt_series.index:
                timegpt_series = update_timegpt_series(timegpt_series, history_df)
            timegpt_pred = timegpt_series[current_prediction_timestamp]
            X_meta_test["timegpt"] = timegpt_pred

        # Get final prediction from ridge model
        final_prediction = ridge_model.predict(X_meta_test)
        prediction_value = final_prediction[0]

        X_meta_test["ridge"] = prediction_value

        indiv_model_preds.append(X_meta_test)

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

    if plot_indiv_model_preds:
        plt.figure(figsize=(12, 6))
        for model_name in ["xgboost", "lightgbm", "catboost", "timegpt", "ridge"]:
            if model_name in indiv_model_preds_df.columns:
                plt.plot(
                    indiv_model_preds_df.index,
                    indiv_model_preds_df[model_name],
                    label=model_name,
                )
        plt.title(f"Individual Model Predictions for Building {building_id}")
        plt.xlabel("Index")
        plt.ylabel("Predicted Cooling Load")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            Config.ENSEMBLE_RESULTS_DIR
            / "figures"
            / f"indiv_model_preds_{building_id}.png"
        )
        plt.close()

    logger.info(f"Finished walk-forward prediction for building {building_id}.")
    return predictions_list


with open(".nixtla-api", "r") as f:
    api_key = f.read().strip()
client = nixtla.NixtlaClient(api_key=api_key)


def update_timegpt_series(series: pd.Series, history_df: pd.DataFrame) -> pd.Series:
    if not isinstance(history_df.index, pd.DatetimeIndex):
        raise ValueError(
            "history_df index must be a DatetimeIndex for TimeGPT series update."
        )

    # timegpt only accepts non-nan values
    if history_df[Config.TARGET_COL].isnull().any():
        # find the timestamps of the last non-NaN value, and the first of that continuous stretch of non-NaN values
        last_non_nan_index = history_df[Config.TARGET_COL].last_valid_index()
        while last_non_nan_index > history_df.index[0] and pd.isna(  # type: ignore
            history_df.at[last_non_nan_index, Config.TARGET_COL]
        ):
            last_non_nan_index -= pd.Timedelta(hours=1)  # type: ignore
        if last_non_nan_index == history_df.index[0]:
            raise ValueError(
                "The history_df does not have any valid data before the first NaN value."
            )

        last_before_nan_index = last_non_nan_index
        while last_before_nan_index > history_df.index[0] and pd.notna(  # type: ignore
            history_df.at[last_before_nan_index, Config.TARGET_COL]
        ):
            last_before_nan_index -= pd.Timedelta(hours=1)  # type: ignore
        last_before_nan_index += pd.Timedelta(  # type: ignore
            hours=1
        )  # move to the next hour after the last valid index

        if last_before_nan_index == last_non_nan_index:
            raise ValueError(
                "The history_df does not have any valid data before the first NaN value."
            )
        # drop rows before the first valid index
        history_df = history_df[history_df.index >= last_before_nan_index]  # type: ignore
        logger.info(
            f"Dropping rows before {last_before_nan_index} due to NaN values in history_df."
        )

        history_df = history_df[history_df.index <= last_non_nan_index]
        logger.info(
            f"Dropping rows after {last_non_nan_index} due to NaN values in history_df."
        )

    # timegpt needs column with datetime index named ds
    old_index_name = history_df.index.name
    if old_index_name is None:
        old_index_name = "index"  # fallback if index has no name
    history_df = history_df.reset_index()
    history_df.rename(columns={old_index_name: "ds"}, inplace=True)

    forecast_df = client.forecast(
        df=history_df,
        h=24,
        freq="h",
        target_col=Config.TARGET_COL,
        time_col="ds",
    )

    forecast_df.rename(
        columns={"TimeGPT": "timegpt_prediction", "ds": "record_timestamp"},
        inplace=True,
    )
    forecast_df.set_index("record_timestamp", inplace=True)
    forecast_series = forecast_df["timegpt_prediction"]

    # combine with the existing series
    combined_series = pd.concat([series, forecast_series])

    # if there are any overlapping indices, raise an error
    if not combined_series.index.is_unique:
        logger.error(
            f"Overlapping indices found in the combined series: {combined_series.index[combined_series.index.duplicated()]}"
        )
        raise ValueError(
            "The combined series has overlapping indices. "
            "Please ensure the input series and forecast series have unique indices."
        )

    return combined_series
