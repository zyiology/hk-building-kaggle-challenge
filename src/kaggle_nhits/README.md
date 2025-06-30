# NHiTS Model for Kaggle Competition Data

This directory contains scripts to train an NHiTS (Neural Hierarchical Interpolation for Time Series Forecasting) model on the Kaggle competition data and generate predictions.

## Workflow

1.  **Data Processing (`data_processing_kaggle_nhits.py`):**
    *   Loads cooling load data for individual Kaggle buildings.
    *   Loads weather data (temperature, humidity, solar radiation, wind, dewpoint, rainfall), public holiday data, and cyclone data.
    *   Merges these data sources.
    *   Processes the data into the format required by the NHiTS model: `unique_id`, `ds` (timestamp), `y` (target variable), and future exogenous features (weather, holidays, cyclones).
    *   The main function to use is `load_all_buildings_for_nhits()`.

2.  **Training (`train_nhits_kaggle.py`):**
    *   Loads the processed data from `data_processing_kaggle_nhits.py`.
    *   Prepares data splits:
        *   Separates data into training, validation (implicitly handled by NeuralForecast during fit), and test sets.
        *   Can create a generalization set by holding out specific buildings to test cross-building generalization.
        *   Generates static features (e.g., one-hot encoded building IDs) if configured.
    *   Initializes and trains the NHiTS model using configurations from `src/config.py` (specifically `Config.NHITS_MODEL_CONFIG`, `Config.HORIZON`, `Config.INPUT_SIZE`, `Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS`).
    *   Saves the trained model (to `Config.NHITS_KAGGLE_MODEL_SAVE_PATH`), static features DataFrame (to `Config.NHITS_KAGGLE_STATIC_DF_CSV_PATH`), and data splits (to `Config.NHITS_KAGGLE_DATA_SPLITS_PKL_PATH`).
    *   Evaluates the model on test and generalization sets, saving plots to `Config.NHITS_KAGGLE_RESULTS_DIR`.
    *   To run training: `python src/kaggle_nhits/train_nhits_kaggle.py`

3.  **Prediction (`predict_nhits_kaggle.py`):**
    *   Loads the trained NHiTS model and static features.
    *   Loads all processed Kaggle building data (which includes historical actuals and future exogenous features for the prediction periods).
    *   For each building and its specified prediction window (from `Config.PREDICTION_DATES`):
        *   Prepares the historical input data (`df`) and future exogenous data (`futr_df`).
        *   Calls the model's `predict` method.
    *   Formats the predictions into the Kaggle submission format (`building_id`, `prediction_time`, `predicted_load`).
    *   Saves the submission file to a CSV in the directory specified by `PREDICTION_OUTPUT_DIR` in the script (e.g., `results/nhits_kaggle/predictions/`).
    *   To generate predictions: `python src/kaggle_nhits/predict_nhits_kaggle.py`

4.  **Evaluation Utilities (`evaluate_nhits_kaggle.py`):**
    *   Contains helper functions (`evaluate_model_on_set`, `plot_forecasts_for_meter`) used by the training script to assess model performance and visualize forecasts.

## Configuration

Key parameters, file paths, and model configurations are managed in `src/config.py`. Relevant sections for this workflow include:

*   `Config.NHITS_KAGGLE_*` paths for model, results, static features, and data splits.
*   `Config.HORIZON`, `Config.INPUT_SIZE` for forecasting parameters.
*   `Config.NHITS_MODEL_CONFIG` for NHiTS model hyperparameters.
*   `Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS` for the list of future exogenous features.
*   `Config.KAGGLE_BUILDING_COOLING_LOAD_PATH` for paths to raw Kaggle building data.
*   `Config.PREDICTION_DATES` for specifying the prediction periods for each building.

## Requirements

Ensure you have the necessary libraries installed, including `neuralforecast`, `pandas`, `scikit-learn`, `matplotlib`, and their dependencies (especially `pytorch`). The environment should be set up to use a GPU if `accelerator: "gpu"` is set in `NHITS_MODEL_CONFIG`.
Make sure all data files (Kaggle building loads, weather data, holidays, cyclones) are placed in the correct locations as expected by `data_processing_kaggle_nhits.py` and `src/config.py`.
