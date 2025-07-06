import logging
import joblib
import pandas as pd
from catboost import CatBoostRegressor
from src.stacked_catboost.feature_engineering import get_feature_sets
from src.stacked_catboost.file_utils import save_models
from src.config import Config

logger = logging.getLogger(__name__)

def train_stacked_catboost(
    X,
    y,
    quick_train=True,
    id="ab",
    existing_model_stage1=None,
    existing_model_stage2=None,
):
    """
    Trains a two-stage CatBoost model.

    Args:
        X (pd.DataFrame): Feature DataFrame.
        y (pd.Series): Target series.
        quick_train (bool, optional): Whether to use a smaller number of iterations for faster training. Defaults to True.
        id (str, optional): Identifier for the model. Defaults to "ab".
        existing_model_stage1 (CatBoostRegressor, optional): Pre-trained stage 1 model for fine-tuning. Defaults to None.
        existing_model_stage2 (CatBoostRegressor, optional): Pre-trained stage 2 model for fine-tuning. Defaults to None.

    Returns:
        tuple: A tuple containing the trained stage 1 and stage 2 models, and the data required for diagnostics.
    """
    time_features, exo_features = get_feature_sets(X.columns.tolist())

    # --- Stage 1: Train on time-based features ---
    logger.info(f"Training Stage 1 CatBoost model on time features for {id}...")
    X_time = X[time_features]

    cat_features = X_time.select_dtypes(include=["category"]).columns.tolist()

    model_stage1 = existing_model_stage1 or CatBoostRegressor(
        iterations=100 if quick_train else 1000,
        learning_rate=0.1,
        depth=6,
        loss_function="RMSE",
        verbose=100,
        cat_features=cat_features,
        random_seed=Config.RANDOM_SEED,
    )
    model_stage1.fit(X_time, y, init_model=existing_model_stage1)

    # --- Stage 2: Train on residuals using exogenous features ---
    logger.info(f"Training Stage 2 CatBoost model on residuals for {id}...")
    predictions_stage1 = model_stage1.predict(X_time)
    residuals = y - predictions_stage1

    X_exo = X[exo_features]
    cat_features_exo = X_exo.select_dtypes(include=["category"]).columns.tolist()

    model_stage2 = existing_model_stage2 or CatBoostRegressor(
        iterations=100 if quick_train else 1000,
        learning_rate=0.1,
        depth=6,
        loss_function="RMSE",
        verbose=100,
        cat_features=cat_features_exo,
        random_seed=Config.RANDOM_SEED,
    )
    model_stage2.fit(X_exo, residuals, init_model=existing_model_stage2)

    save_models(model_stage1, model_stage2, id)

    # --- Prepare data for diagnostics ---
    diag_data = {
        "X_time": X_time,
        "y": y,
        "X_exo": X_exo,
        "residuals": residuals,
        "time_features": time_features,
        "exo_features": exo_features,
        "building_ids": X[Config.BUILDING_ID_COL] if Config.BUILDING_ID_COL in X else None
    }

    return model_stage1, model_stage2, diag_data

