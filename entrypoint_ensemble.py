from src.ensemble.train_overall import train_ensemble
import torch

torch.set_float32_matmul_precision("high")

if __name__ == "__main__":
    train_ensemble()
