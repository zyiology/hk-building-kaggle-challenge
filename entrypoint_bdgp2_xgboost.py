from src.xgboost.train_on_bdgp2 import main as main_xgboost_bdgp2
from src.xgboost.predict_on_kaggle import main as main_xgboost_kaggle

import argparse
import logging
import datetime

if __name__ == "__main__":
    log_filepath = f"logs/bdgp2_xgboost_training_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_filepath)],
    )

    # Parse command line arguments
    parser = argparse.ArgumentParser(
        description="Train XGBoost model on BDGP2 dataset."
    )
    parser.add_argument(
        "--no-tune",
        action="store_true",
        help="Skip hyperparameter tuning and use default parameters.",
    )
    args = parser.parse_args()

    # main_xgboost_bdgp2(run_hyperparameter_tuning=not args.no_tune)
    main_xgboost_kaggle()
