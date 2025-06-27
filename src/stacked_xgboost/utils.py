import pandas as pd
from pathlib import Path
import logging
from src.config import Config

logger = logging.getLogger(__name__)


def validate_columns(df: pd.DataFrame) -> bool:
    """
    Validate that the DataFrame contains the required columns for TimeGPT. For standardization,
    all dataframes will adhere to this naming convention.
    """
    missing_columns = [col for col in Config.REQUIRED_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"DataFrame is missing required columns: {missing_columns}")

    if df.index.name != Config.INDEX_NAME:
        raise ValueError(
            f"DataFrame index must be named '{Config.INDEX_NAME}', but is '{df.index.name}'"
        )
    return True


def save_df_csv(df: pd.DataFrame, filepath: Path):
    """
    Save a DataFrame to a CSV file, ensuring the directory exists.
    """
    filepath.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(filepath, index=False)
    logger.info(f"DataFrame saved to {filepath}")
