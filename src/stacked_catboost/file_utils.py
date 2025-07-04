import logging
import joblib
from datetime import datetime
import pandas as pd

from src.config import Config

logger = logging.getLogger(__name__)


def save_models(model_stage1, model_stage2, building_id):
    """Save trained models to disk."""
    logger.info(f"Saving models for building {building_id}...")
    joblib.dump(
        model_stage1, Config.STACKED_CATBOOST_RESULTS_DIR / f"catboost_model_stage1_{building_id}.joblib"
    )
    joblib.dump(
        model_stage2, Config.STACKED_CATBOOST_RESULTS_DIR / f"catboost_model_stage2_{building_id}.joblib"
    )
    logger.info("Models saved successfully.")


def save_submission_csv(predictions_df):
    """Prepare submission CSV from predictions DataFrame."""
    submission_df = predictions_df.copy()

    # building_id needs to follow the format Building{building_id}_{row_index}
    # Create a counter that starts at 1 for each building_id
    submission_df["row_index"] = submission_df.groupby("building_id").cumcount() + 1
    submission_df["building_id"] = (
        "Building"
        + submission_df["building_id"].astype(str)
        + "_"
        + submission_df["row_index"].astype(str)
    )
    # Drop the temporary row_index column
    submission_df = submission_df.drop(columns=["row_index"])

    # any negative predictions should be set to 0
    submission_df["predicted_load"] = submission_df["predicted_load"].clip(lower=0)
    submission_csv_path = (
        Config.STACKED_CATBOOST_RESULTS_DIR
        / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_submission.csv"
    )
    submission_csv_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(submission_csv_path, index=False)
    logger.info(f"Submission CSV prepared successfully at {submission_csv_path}")
