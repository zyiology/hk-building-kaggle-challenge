from pathlib import Path
from neuralforecast.losses.pytorch import MAE
import pandas as pd


class Config:
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    print(f"Project root directory: {PROJECT_ROOT}")

    RANDOM_SEED = 42

    BUILDING_IDS = ["A", "B", "C", "D"]  # List of building IDs for the Kaggle dataset
    AB_FILTER = [
        pd.Timestamp("2024-01-01 00:00:00"),
        pd.Timestamp("2025-01-30 23:00:00"),
    ]
    CD_FILTER = [
        pd.Timestamp("2024-05-01 00:00:00"),
        pd.Timestamp("2024-06-30 23:00:00"),
    ]

    BUILDING_DATA_DIR = PROJECT_ROOT / "data" / "cooling_load_calculated"

    HOLIDAY_DATA_PATH = PROJECT_ROOT / "data" / "public_holidays_calendar.csv"

    CYCLONE_DATA_PATH = PROJECT_ROOT / "data" / "cyclone_data.csv"

    WEATHER_FOLDER = PROJECT_ROOT / "data" / "hk_weather"
    AIR_TEMPERATURE_DATA_PATH = WEATHER_FOLDER / "air_temp_consolidated.csv"
    HUMIDITY_DATA_PATH = WEATHER_FOLDER / "humidity_consolidated.csv"
    INSOLATION_DATA_PATH = WEATHER_FOLDER / "insolation_consolidated.csv"
    WIND_DATA_PATH = WEATHER_FOLDER / "wind_consolidated.csv"
    RAINFALL_DATA_PATH = WEATHER_FOLDER / "daily_SHA_RF_ALL.csv"
    DEWPOINT_DATA_PATH = WEATHER_FOLDER / "20250217-1027-daily_SHA_DEW_ALL.csv"

    TIMEGPT_DATA_DIR = PROJECT_ROOT / "data" / "timegpt_cached"

    EXO_WEATHER_COLUMNS_ENSEMBLE = [
        "temperature",
        "humidity",
        "global_solar_rad",
        "direct_solar_rad",
        "diffuse_solar_rad",
        "wind_speed",
        "rainfall_daily",
        "dewpoint_temp_daily",
        "is_cyclone",
    ]

    ENSEMBLE_RESULTS_DIR = PROJECT_ROOT / "results" / "ensemble"
    STACKED_CATBOOST_RESULTS_DIR = PROJECT_ROOT / "results" / "stacked_catboost"
    STACKED_ENSEMBLE_RESULTS_DIR = PROJECT_ROOT / "results" / "stacked_ensemble"

    # Original NHiTS paths (BDGP2)
    NHITS_BDGP2_MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "nhits_bdgp2_model"
    NHITS_BDGP2_RESULTS_DIR = PROJECT_ROOT / "results" / "nhits_bdgp2" / "figures"
    NHITS_BDGP2_STATIC_DF_CSV_PATH = PROJECT_ROOT / "data" / "nhits_bdgp2_static_df.csv"
    NHITS_BDGP2_DATA_SPLITS_PKL_PATH = (
        PROJECT_ROOT / "data" / "nhits_bdgp2_data_splits.pkl"
    )
    IDS_TO_SKIP_PATH = (
        PROJECT_ROOT / "src" / "nhits" / "ids_to_skip.csv"
    )  # May not be used for Kaggle

    # New NHiTS paths (Kaggle)
    NHITS_KAGGLE_MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "nhits_kaggle_model"
    NHITS_KAGGLE_RESULTS_DIR = PROJECT_ROOT / "results" / "nhits_kaggle" / "figures"
    NHITS_KAGGLE_STATIC_DF_CSV_PATH = (
        PROJECT_ROOT / "data" / "nhits_kaggle_static_df.csv"
    )
    NHITS_KAGGLE_DATA_SPLITS_PKL_PATH = (
        PROJECT_ROOT / "data" / "nhits_kaggle_data_splits.pkl"
    )

    # LSTM_PATH
    LSTM_BDGP2_MODEL_SAVE_PATH = PROJECT_ROOT / "models" / "lstm_bdgp2_model"
    LSTM_BDGP2_RESULTS_DIR = PROJECT_ROOT / "results" / "lstm_bdgp2" / "figures"

    # Forecasting Parameters
    HORIZON = (
        24 * 30
    )  # Forecasting horizon (e.g., 30 days of hourly data). This matches Kaggle's longest prediction. Can be tuned.
    INPUT_SIZE_MULTIPLIER = 6  # Multiplier for horizon to get input_size
    INPUT_SIZE = INPUT_SIZE_MULTIPLIER * HORIZON
    GENERALIZATION_SET_RATIO = 0.00  # 5% of time series for generalization

    # Model Hyperparameters
    NHITS_MODEL_CONFIG = {
        "mlp_units": [[256, 256], [256, 256], [256, 256]],
        "n_pool_kernel_size": [2, 2, 1],
        "n_freq_downsample": [4, 2, 1],
        "learning_rate": 5e-4,
        "max_steps": 50000,
        # val_check_steps is the number of training steps (batches) between validation runs.
        # If you want to validate at the end of each epoch, you should calculate the number of
        # steps per epoch (total_samples / batch_size) and set it here.
        # A fixed value might not correspond to a full epoch if data changes.
        "val_check_steps": 2,
        "early_stop_patience_steps": 4,  # Increased from 3
        "loss": MAE(),
        "valid_loss": MAE(),
        "scaler_type": "standard",
        "random_seed": 42,
        "accelerator": "gpu",
        "devices": 1,  # Specify the number of GPUs to use
        "batch_size": 2,  # This will be per-GPU, for an effective batch size of 32
        # "accumulate_grad_batches": 16,  # To achieve an effective batch size of 32
    }

    TCN_MODEL_CONFIG = {
        "kernel_size": 2,
        "val_check_steps": 231,
        "batch_size": 1,
        "early_stop_patience_steps": 4,
        "accelerator": "gpu",
        "random_seed": 42,
        "accumulate_grad_batches": 16,
    }

    LSTM_MODEL_CONFIG = {
        "val_check_steps": 231,
        "batch_size": 1,
        "early_stop_patience_steps": 4,
        "accelerator": "gpu",
        "random_seed": 42,
        "accumulate_grad_batches": 16,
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

    # Define weather columns to be used for Kaggle NHiTS model
    # These are the names *after* any renaming in the data loading step,
    # and are the names the NHiTS model will expect in futr_exog_list.
    EXO_WEATHER_COLUMNS_KAGGLE_NHITS = [
        "temperature",
        "humidity",
        "global_solar_rad",
        "direct_solar_rad",
        "diffuse_solar_rad",
        "wind_speed",
        "dewpoint_temp_daily",
        "rainfall_daily",
        "is_public_holiday",  # Adding holiday/cyclone as potential exogenous features
        "is_cyclone",
    ]

    OTHER_COLUMN_MAPPING = {
        "unique_id": "building_id",
        "timestamp": "ds",
        "total_cooling_load": "y",
        "record_timestamp": "ds",
    }
    EXO_OTHER_COLUMNS = ["building_id"]

    MODEL_OUTPUT_DIR = Path("results/xgboost_stacked/")
    BDGP2_XGB_MODEL_FILEPATH = MODEL_OUTPUT_DIR / "bdgp2_xgb_model.json"
    BDGP2_PREPROCESSED_DATA_SAVE_PATH = (
        MODEL_OUTPUT_DIR / "preprocessed_bdgp2_data_for_training.csv"
    )
    BDGP2_FEATURE_ENGINEERED_DATA_SAVE_PATH = (
        MODEL_OUTPUT_DIR / "feature_engineered_bdgp2_data_for_training.csv"
    )
    KAGGLE_PREPROCESSED_DATA_SAVE_PATH = (
        MODEL_OUTPUT_DIR / "preprocessed_kaggle_data_for_training.csv"
    )

    REQUIRED_COLUMNS = ["building_id", "y"]
    TIMESTAMP_COL = "ds"
    TARGET_COL = "y"  # The target column for training and evaluation
    BUILDING_ID_COL = "building_id"  # Column for building identifiers

    # Define file paths (assuming the script is run from the project root or paths are adjusted accordingly)
    KAGGLE_BUILDING_COOLING_LOAD_PATH = {
        "A": "data/cooling_load_calculated/Building_A_summary_table.csv",
        "B": "data/cooling_load_calculated/Building_B_summary_table.csv",
        "C": "data/cooling_load_calculated/Building_C_summary_table.csv",
        "D": "data/cooling_load_calculated/Building_D_summary_table.csv",
    }

    PREDICTION_DATES = {
        "A": ["2025-01-01 00:00:00", "2025-01-30 23:00:00"],
        "B": ["2025-01-01 00:00:00", "2025-01-30 23:00:00"],
        "C": ["2024-06-01 00:00:00", "2024-06-30 23:00:00"],
        "D": ["2024-06-01 00:00:00", "2024-06-30 23:00:00"],
    }
