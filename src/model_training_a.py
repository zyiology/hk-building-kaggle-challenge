import pandas as pd

# from statsmodels.tsa.ar_model import AutoReg # For Linear AR
from statsmodels.tsa.vector_ar.var_model import VAR  # For VAR
# For LSTM/GRU:
# import numpy as np
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import LSTM, GRU, Dense

# ...existing imports...
from xgboost import XGBRegressor
from sklearn.multioutput import MultiOutputRegressor
from scipy.sparse import spmatrix
import numpy as np


def train_xgboost(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    max_lags: int = 5,
    xgb_params: dict | None = None,
    recursive: bool = True,
):
    """
    Trains an XGBoost model for multivariate time-series forecasting.

    1. Build lag-features for all series up to max_lags
    2. Fit a MultiOutputRegressor(XGBRegressor) on (X_train, y_train)
    3. If recursive=True, forecast one step at a time, feeding predictions back as lags

    Args:
        train_data: chronologically ordered DataFrame
        test_data: DataFrame with the same columns, index defines forecast horizon
        max_lags: how many past steps to use
        xgb_params: dict of XGBRegressor hyperparams
        recursive: whether to forecast recursively (True) or direct (False)

    Returns:
        predictions_df: DataFrame of size test_data.shape
        model_info: dict with params and eval info
    """

    # 1) Create supervised dataset
    def make_supervised(df):
        cols, names = [], []
        for col in df.columns:
            for lag in range(1, max_lags + 1):
                cols.append(df[col].shift(lag))
                names.append(f"{col}_lag{lag}")
        sup = pd.concat(cols, axis=1)
        sup.columns = names
        return sup

    sup = make_supervised(train_data)
    y = train_data.iloc[max_lags:]
    X = sup.iloc[max_lags:]
    X_train, y_train = X, y

    # 2) Fit the model
    if xgb_params is None:
        xgb_params = {
            "n_estimators": 100,
            "max_depth": 3,
            "learning_rate": 0.1,
            "random_state": 42,
        }
    base = XGBRegressor(**xgb_params)
    model = MultiOutputRegressor(base)
    model.fit(X_train, y_train)

    # 3) Forecast with optimizations
    n_forecast = len(test_data)
    n_features = len(train_data.columns)

    # Pre-allocate predictions array
    preds = np.zeros((n_forecast, n_features))

    # Create efficient rolling buffer using numpy array
    # Buffer holds last max_lags + n_forecast values
    buffer_size = max_lags + n_forecast
    buffer = np.zeros((buffer_size, n_features))

    # Initialize buffer with last max_lags values from training data
    buffer[:max_lags] = train_data.iloc[-max_lags:].values

    # Pre-allocate feature array for predictions
    feature_names = [
        f"{col}_lag{lag}"
        for col in train_data.columns
        for lag in range(1, max_lags + 1)
    ]
    X_pred = np.zeros((1, len(feature_names)))

    print(f"Starting forecasting for {n_forecast} steps...")

    for i in range(n_forecast):
        if i % max(1, n_forecast // 10) == 0:
            print(f"Forecasting step {i + 1}/{n_forecast}...")

        # Build features from buffer efficiently
        feat_idx = 0
        current_pos = max_lags + i

        for col_idx in range(n_features):
            for lag in range(1, max_lags + 1):
                X_pred[0, feat_idx] = buffer[current_pos - lag, col_idx]
                feat_idx += 1

        # Predict
        y_pred_res = model.predict(X_pred)
        if isinstance(y_pred_res, spmatrix):
            raise ValueError(
                "Sparse matrix returned by model.predict, check your data and model."
            )

        y_pred = y_pred_res[0]

        # Store prediction
        preds[i] = y_pred
        buffer[current_pos] = y_pred

    # Convert back to DataFrame
    predictions_df = pd.DataFrame(
        preds, index=test_data.index, columns=train_data.columns
    )

    model_info = {
        "params": {
            "max_lags": max_lags,
            "xgb_params": xgb_params,
            "recursive": recursive,
        },
        "model_object": model,
    }
    return predictions_df, model_info


# def train_xgboost(
#     train_data: pd.DataFrame,
#     test_data: pd.DataFrame,
#     max_lags: int = 5,
#     xgb_params: dict | None = None,
#     recursive: bool = True,
# ):
#     """
#     Trains an XGBoost model for multivariate time-series forecasting.

#     1. Build lag-features for all series up to max_lags
#     2. Fit a MultiOutputRegressor(XGBRegressor) on (X_train, y_train)
#     3. If recursive=True, forecast one step at a time, feeding predictions back as lags

#     Args:
#         train_data: chronologically ordered DataFrame
#         test_data: DataFrame with the same columns, index defines forecast horizon
#         max_lags: how many past steps to use
#         xgb_params: dict of XGBRegressor hyperparams
#         recursive: whether to forecast recursively (True) or direct (False)

#     Returns:
#         predictions_df: DataFrame of size test_data.shape
#         model_info: dict with params and eval info
#     """

#     # 1) Create supervised dataset
#     def make_supervised(df):
#         cols, names = [], []
#         for col in df.columns:
#             for lag in range(1, max_lags + 1):
#                 cols.append(df[col].shift(lag))
#                 names.append(f"{col}_lag{lag}")
#         sup = pd.concat(cols, axis=1)
#         sup.columns = names
#         return sup

#     sup = make_supervised(train_data)
#     y = train_data.iloc[max_lags:]
#     X = sup.iloc[max_lags:]
#     X_train, y_train = X, y

#     # 2) Fit the model
#     if xgb_params is None:
#         xgb_params = {
#             "n_estimators": 100,
#             "max_depth": 3,
#             "learning_rate": 0.1,
#             "random_state": 42,
#         }
#     base = XGBRegressor(**xgb_params)
#     model = MultiOutputRegressor(base)
#     model.fit(X_train, y_train)

#     # 3) Forecast
#     preds: list[np.ndarray] = []
#     # buffer holds the most recent known+predicted values
#     buffer = train_data.copy()
#     for i in range(len(test_data)):
#         if i % (len(test_data) // 10) == 0:
#             print(f"Forecasting step {i + 1}/{len(test_data)}...")

#         # build one row of features
#         last_window = buffer.iloc[-max_lags:]
#         feat = {}
#         for col in train_data.columns:
#             for lag in range(1, max_lags + 1):
#                 feat[f"{col}_lag{lag}"] = last_window[col].iloc[-lag]
#         X_pred = pd.DataFrame([feat])
#         y_pred_res = model.predict(X_pred)
#         if isinstance(y_pred_res, spmatrix):
#             raise ValueError(
#                 "Sparse matrix returned by model.predict, check your data and model."
#             )

#         # print(f"Shape of y_pred_res: {y_pred_res.shape}")
#         # print(f"y_pred_res: {y_pred_res}")
#         y_pred: np.ndarray = y_pred_res[0]
#         preds.append(y_pred)

#         # this is inefficient, need to preallocate
#         buffer.loc[len(buffer)] = y_pred
#     predictions_df = pd.DataFrame(
#         preds, index=test_data.index, columns=train_data.columns
#     )

#     model_info = {
#         "params": {
#             "max_lags": max_lags,
#             "xgb_params": xgb_params,
#             "recursive": recursive,
#         },
#         "model_object": model,
#     }
#     return predictions_df, model_info


def train_var(
    train_data: pd.DataFrame,
    test_data: pd.DataFrame,
    max_lags: int = 5,
    select_lag_by_aic: bool = True,
):
    """
    Trains a Vector Autoregression (VAR) model and forecasts test_data.
    Args:
        train_data: DataFrame of training data (chronologically ordered)
        test_data: DataFrame of test data (for forecasting horizon)
        max_lags: Maximum lag order to consider
        select_lag_by_aic: If True, select lag order by AIC, else use max_lags
    Returns:
        predictions_df: DataFrame of predictions for test_data
        model_info: dict with model parameters and summary
    """
    print(
        f"Training VAR model (max_lags={max_lags}, select_lag_by_aic={select_lag_by_aic})..."
    )
    # Fit VAR model
    model = VAR(train_data)
    if select_lag_by_aic:
        lag_results = model.select_order(maxlags=max_lags)
        lag_order = lag_results.aic
        if pd.isna(lag_order):
            lag_order = max_lags  # fallback
    else:
        lag_order = max_lags

    results = model.fit(lag_order)
    print(f"Selected lag order: {lag_order}")

    # Forecast for the length of test_data
    n_forecast = len(test_data)
    input_data = train_data.values[-lag_order:]
    forecast = results.forecast(y=input_data, steps=n_forecast)
    predictions_df = pd.DataFrame(
        forecast, index=test_data.index, columns=test_data.columns
    )

    model_info = {"params": {"lag_order": lag_order}, "summary": str(results.summary())}
    print("VAR training and prediction complete.")
    return predictions_df, model_info


# Add train_gru, train_arima, train_prophet functions similarly
