from src.ensemble.train_overall import main as train_ensemble
import torch
import logging
import datetime
import os

log_filepath = f"logs/ensemble/{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
os.makedirs(os.path.dirname(log_filepath), exist_ok=True)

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

matmul_precision = "high"
torch.set_float32_matmul_precision(matmul_precision)
logger.info(f"Torch float32 matmul precision set to '{matmul_precision}'.")

if __name__ == "__main__":
    train_ensemble(use_cached_ab=False, quick_train=False, use_timegpt=False)
