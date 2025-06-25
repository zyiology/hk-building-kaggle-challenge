from pathlib import Path
from neuralforecast.losses.pytorch import MAE


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    print(f"Project root directory: {PROJECT_ROOT}")
    MODEL_SAVE_PATH = PROJECT_ROOT / "nhits_model.pth"
    IDS_TO_SKIP_PATH = PROJECT_ROOT / "src" / "nhits" / "ids_to_skip.csv"
    RESULTS_DIR = PROJECT_ROOT / "results" / "figures"
    static_df_csv_path = PROJECT_ROOT / "data" / "static_df_all.csv"

    # Forecasting Parameters
    HORIZON = 24 * 30  # Forecasting horizon (e.g., 30 days of hourly data)
    INPUT_SIZE_MULTIPLIER = 2  # Multiplier for horizon to get input_size
    INPUT_SIZE = INPUT_SIZE_MULTIPLIER * HORIZON
    GENERALIZATION_SET_RATIO = 0.05  # 5% of time series for generalization

    # Model Hyperparameters
    NHITS_MODEL_CONFIG = {
        "mlp_units": [[512, 512], [512, 512], [512, 512]],
        "n_pool_kernel_size": [2, 2, 1],
        "n_freq_downsample": [4, 2, 1],
        "learning_rate": 1e-3,
        "max_steps": 50000,
        "val_check_steps": 1000,
        "early_stop_patience_steps": 5,
        "loss": MAE(),
        "valid_loss": MAE(),
        "scaler_type": "robust",
        "random_seed": 42,
        "accelerator": "gpu",
        "batch_size": 4,
    }

    FORCE_OVERRIDE = False  # Set to True to force re-training of the model
