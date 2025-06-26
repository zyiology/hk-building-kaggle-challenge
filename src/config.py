from pathlib import Path
from neuralforecast.losses.pytorch import MAE


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    print(f"Project root directory: {PROJECT_ROOT}")
    MODEL_SAVE_PATH = PROJECT_ROOT / "nhits_model_NODEWPOINT"
    IDS_TO_SKIP_PATH = PROJECT_ROOT / "src" / "nhits" / "ids_to_skip.csv"
    RESULTS_DIR = PROJECT_ROOT / "results" / "figures"
    static_df_csv_path = PROJECT_ROOT / "data" / "static_df_all.csv"

    # Forecasting Parameters
    HORIZON = 24 * 30  # Forecasting horizon (e.g., 30 days of hourly data)
    INPUT_SIZE_MULTIPLIER = 12  # Multiplier for horizon to get input_size
    INPUT_SIZE = INPUT_SIZE_MULTIPLIER * HORIZON
    GENERALIZATION_SET_RATIO = 0.05  # 5% of time series for generalization

    # Model Hyperparameters
    NHITS_MODEL_CONFIG = {
        "mlp_units": [[512, 512], [512, 512], [512, 512]],
        "n_pool_kernel_size": [2, 2, 1],
        "n_freq_downsample": [4, 2, 1],
        "learning_rate": 5e-4,
        "max_steps": 50000,
        # val_check_steps is the number of training steps (batches) between validation runs.
        # If you want to validate at the end of each epoch, you should calculate the number of
        # steps per epoch (total_samples / batch_size) and set it here.
        # A fixed value might not correspond to a full epoch if data changes.
        "val_check_steps": 231,
        "early_stop_patience_steps": 10,  # Increased from 3
        "loss": MAE(),
        "valid_loss": MAE(),
        "scaler_type": "robust",
        "random_seed": 42,
        "accelerator": "gpu",
        "devices": 1,  # Specify the number of GPUs to use
        "batch_size": 1,  # This will be per-GPU, for an effective batch size of 32
        "accumulated_grad_batches": 16,  # To achieve an effective batch size of 32
    }

    FORCE_OVERRIDE = False

    # WEATHER_COLUMNS_TO_USE: Defines the list of exogenous weather features to be used
    # across different models and datasets (BDGP2 and Kaggle).
    # These names are considered canonical. Data preprocessing scripts are responsible
    # for loading raw weather data and renaming their relevant columns to these exact names
    # before they are passed to feature engineering.
    # Example names: "airTemperature", "windSpeed", "relativeHumidity", "dewTemperature",
    # "globalSolarRadiation", "directSolarRadiation", "diffuseSolarRadiation", "rainfall".
    # The model trained on BDGP2 data will only use these features, and the Kaggle
    # prediction pipeline will also be restricted to these features from the Kaggle dataset.
    # WEATHER_COLUMNS_TO_USE = ["airTemperature", "windSpeed", "dewTemperature"]  # ,
    WEATHER_COLUMN_MAPPING = {
        "airTemperature": "temperature",
        "windSpeed": "wind_speed",
        "dewTemperature": "dewpoint_temp_daily",
    }
    EXO_WEATHER_COLUMNS = list(WEATHER_COLUMN_MAPPING.values())
    EXO_WEATHER_COLUMNS_BDGP2 = list(WEATHER_COLUMN_MAPPING.keys())
    OTHER_COLUMN_MAPPING = {"ds": "timestamp", "unique_id": "building_id"}
    EXO_OTHER_COLUMNS = ["building_id"]
