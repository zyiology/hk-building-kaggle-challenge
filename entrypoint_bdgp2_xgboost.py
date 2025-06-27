# from src.xgboost.train_on_bdgp2 import main as main_xgboost_bdgp2
# from src.xgboost.predict_on_kaggle import main as main_xgboost_kaggle
from src.stacked_xgboost.train_on_bdgp2 import main as main_xgboost_bdgp2
from src.stacked_xgboost.predict_on_kaggle import main as main_xgboost_kaggle

import logging
import datetime

if __name__ == "__main__":
    log_filepath = f"logs/bdgp2_xgboost_training_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    # nixtla import will attach root handler, so must
    # clear root handlers to avoid duplicate logs
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)

    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_filepath)],
    )

    logger = logging.getLogger(__name__)
    logger.info("Starting BDGP2 XGBoost training script...")

    # raw_kaggle_df = main_xgboost_bdgp2()
    # main_xgboost_kaggle(raw_kaggle_df)

    raw_kaggle_df = main_xgboost_bdgp2(
        run_hyperparameter_tuning=True, training_mode="finetune"
    )
    main_xgboost_kaggle(raw_kaggle_df)
