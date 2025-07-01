from src.ensemble.load_kaggle_data import load_all_building_dfs
from src.ensemble.feature_engineering import engineer_features
from src.ensemble.train_model import tune_and_train, train_model_cv
from src.ensemble.ridge import train_ridge

from src.config import Config
import pandas as pd
import logging
import joblib
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostRegressor

logger = logging.getLogger(__name__)


def train_ensemble():
    building_dfs = load_all_building_dfs()

    building_df_eng: dict[str, pd.DataFrame] = {}

    # do feature engineering for each building
    for building_id, df in building_dfs.items():
        # Engineer features for the building dataframe
        df_eng = engineer_features(
            df,
            weather_col_config=Config.WEATHER_COLUMN_MAPPING,
            only_engineer_last_row=False,
        )

        building_df_eng[building_id] = df_eng

    # combine A and B dataframes

    ab_pooled_df = pd.concat(
        [building_df_eng["A"], building_df_eng["B"]], ignore_index=False
    )
    ab_pooled_df[Config.BUILDING_ID_COL] = ab_pooled_df[Config.BUILDING_ID_COL].astype(
        "category"
    )

    # rows before filtering
    logger.info(
        f"Combined A and B dataframes have {ab_pooled_df.shape[0]} rows before filtering."
    )

    # drop nans
    ab_pooled_df = ab_pooled_df.dropna()
    logger.info(
        f"Combined A and B dataframes have {ab_pooled_df.shape[0]} rows after filtering."
    )

    # Split the dataframe into features and target variable
    X_ab = ab_pooled_df.drop(columns=["y"])
    y_ab = ab_pooled_df["y"]

    # train xgboost on the combined dataframe
    logger.info("Training XGBoost model...")
    xgboost_param_grid = {
        "max_depth": [6],
        "eta": [0.05],
        "subsample": [0.7, 0.8, 0.9],
        "colsample_bytree": [0.7],
        "alpha": [
            0.0,
        ],
    }
    xgboost_default_params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": Config.RANDOM_SEED,
        "tree_method": "hist",
    }

    # Train the model
    xgboost_model, xgboost_final_params, xgboost_best_rounds = tune_and_train(
        X_ab,
        y_ab,
        model_type="xgboost",
        param_grid=xgboost_param_grid,
        default_params=xgboost_default_params,
        run_hyperparameter_tuning=True,
        n_splits=5,
        num_boost_round_default=1000,
    )
    logger.info("XGBoost model trained successfully.")

    # train a lightgbm model on the combined dataframe
    logger.info("Training LightGBM model...")
    lightgbm_param_grid = {
        "num_leaves": [31, 60],
        "learning_rate": [0.05],
        "feature_fraction": [0.7, 0.8],
        "bagging_fraction": [0.8],
        "bagging_freq": [1],
    }
    lightgbm_default_params = {
        "objective": "regression_l1",
        "metric": "rmse",
        "seed": Config.RANDOM_SEED,
        "n_jobs": -1,
        "verbose": -1,
    }

    lightgbm_model, lightgbm_final_params, lightgbm_best_rounds = tune_and_train(
        X_ab,
        y_ab,
        model_type="lightgbm",
        param_grid=lightgbm_param_grid,
        default_params=lightgbm_default_params,
        run_hyperparameter_tuning=True,
        n_splits=5,
        num_boost_round_default=2000,
    )
    logger.info("LightGBM model trained successfully.")

    # train a catboost model on the combined dataframe
    logger.info("Training CatBoost model...")
    catboost_param_grid = {
        "depth": [6, 8],
        "learning_rate": [0.05],
        "l2_leaf_reg": [1, 3, 5],
        "subsample": [0.8],
    }
    catboost_default_params = {
        "loss_function": "RMSE",
        "eval_metric": "RMSE",
        "random_seed": Config.RANDOM_SEED,
        "verbose": 0,
        "allow_writing_files": False,
    }

    catboost_model, catboost_final_params, catboost_best_rounds = tune_and_train(
        X_ab,
        y_ab,
        model_type="catboost",
        param_grid=catboost_param_grid,
        default_params=catboost_default_params,
        run_hyperparameter_tuning=True,
        n_splits=5,
        num_boost_round_default=2000,
    )
    logger.info("CatBoost model trained successfully.")

    # Train the ridge regression model on the new feature set
    logger.info("Getting out of frame predictions for ridge regression training...")
    # get OOF predictions for the meta-learner
    xgboost_preds, xgboost_model_list = train_model_cv(
        X_ab,
        y_ab,
        model_type="xgboost",
        params=xgboost_final_params,
        num_boost_round=1000,
        early_stopping_rounds=50,
        cv_strategy="grouped",
        n_splits=5,
    )

    lightgbm_preds, lightgbm_model_list = train_model_cv(
        X_ab,
        y_ab,
        model_type="lightgbm",
        params=lightgbm_final_params,
        num_boost_round=1000,
        early_stopping_rounds=50,
        cv_strategy="grouped",
        n_splits=5,
    )

    catboost_preds, catboost_model_list = train_model_cv(
        X_ab,
        y_ab,
        model_type="catboost",
        params=catboost_final_params,
        num_boost_round=1000,
        early_stopping_rounds=50,
        cv_strategy="grouped",
        n_splits=5,
    )

    # train a ridge regression model (via CV) to fuse the above models
    logger.info("Training Ridge Regression model as a meta-learner...")
    ridge_param_grid = {
        "alpha": [0.1, 1.0, 10.0],
    }
    ridge_default_params = {
        "fit_intercept": True,
    }

    # Xy_meta_train = pd.DataFrame(
    #     {
    #         "xgboost": xgboost_preds,
    #         "lightgbm": lightgbm_preds,
    #         "catboost": catboost_preds,
    #         "y": y_ab,
    #     },
    # )
    Xy_meta_train = pd.DataFrame({
        "xgboost":  xgboost_preds.to_numpy(),
        "lightgbm": lightgbm_preds.to_numpy(),
        "catboost": catboost_preds.to_numpy(),
        "y":        y_ab.to_numpy(),
    })

    # drop rows with NaN values in the meta-features
    Xy_meta_train = Xy_meta_train.dropna()

    X_meta_train = Xy_meta_train.drop(columns=["y"])

    # get corresponding target values for the meta-features
    y_meta_train = Xy_meta_train["y"]

    # train the ridge regression model
    ridge_model = train_ridge(
        X_meta_train,
        y_meta_train,
        ridge_param_grid,
        ridge_default_params,
    )

    logger.info("Ridge Regression model trained successfully.")

    # Save the trained models
    logger.info("Saving the trained models...")
    joblib.dump(xgboost_model, "xgboost_model.joblib")
    joblib.dump(lightgbm_model, "lightgbm_model.joblib")
    joblib.dump(catboost_model, "catboost_model.joblib")
    # joblib.dump(ridge_model, "ridge_model.joblib")
    logger.info("Models saved successfully.")

    # forecast the test set using the trained models
    logger.info("Forecasting the test set using the trained models...")

    # forecast on A
    X_a = building_df_eng["A"].drop(columns=["y"])

    y_a = building_df_eng["A"]["y"]

    xgboost_preds = []
    for model in xgboost_model_list:
        if not isinstance(model, xgb.Booster):
            raise TypeError(
                f"Expected model to be of type xgb.Booster, got {type(model)}"
            )
        dtrain = xgb.DMatrix(X_a, enable_categorical=True)
        xgboost_preds.append(model.predict(dtrain))
    xgboost_preds = pd.DataFrame(xgboost_preds).mean(axis=0)

    lightgbm_preds = []
    for model in lightgbm_model_list:
        if not isinstance(model, lgb.Booster):
            raise TypeError(
                f"Expected model to be of type lgb.Booster, got {type(model)}"
            )
        lightgbm_preds.append(model.predict(X_a))
    lightgbm_preds = pd.DataFrame(lightgbm_preds).mean(axis=0)

    catboost_preds = []
    for model in catboost_model_list:
        if not isinstance(model, CatBoostRegressor):
            raise TypeError(
                f"Expected model to be of type CatBoostRegressor, got {type(model)}"
            )
        catboost_preds.append(model.predict(X_a))
    catboost_preds = pd.DataFrame(catboost_preds).mean(axis=0)

    # Prepare the meta-features for the test set
    X_meta_test = pd.DataFrame(
        {
            "xgboost": xgboost_preds,
            "lightgbm": lightgbm_preds,
            "catboost": catboost_preds,
        }
    )

    # apply the ridge regression model to the meta-features
    ridge_preds = ridge_model.predict(X_meta_test)

    # save the predictions
    predictions_df = pd.DataFrame(
        {
            "xgboost": xgboost_preds,
            "lightgbm": lightgbm_preds,
            "catboost": catboost_preds,
            "ridge": ridge_preds,
        }
    )

    predictions_df.to_csv("ensemble_predictions.csv", index=False)

    logger.info("Ensemble training complete.")
