# from src.nhits.train_NHITS import main as train_model
from src.nhits.train_NHITS_gemini import main as train_model
from src.nhits.evaluate_NHITS import evaluate_model_on_kaggle

# from src.kaggle_nhits.train_nhits_kaggle import main
import torch

torch.set_float32_matmul_precision("high")

if __name__ == "__main__":
    train_model()
    evaluate_model_on_kaggle()
    # main()
