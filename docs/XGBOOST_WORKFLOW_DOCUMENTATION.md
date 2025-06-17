# XGBoost Cooling Load Prediction Workflow Documentation

## Overview

This documentation describes the complete workflow for building and training XGBoost models to predict hourly cooling load for office buildings in the Hong Kong Building Kaggle Challenge. The workflow is designed to handle time-series forecasting with proper data leakage prevention and robust validation strategies.

## Project Structure

```
src/xgboost/
├── data_preprocessing.py    # Data loading and preprocessing
├── feature_engineering.py  # Feature creation and transformation
├── modeling.py             # Model training and hyperparameter tuning
├── evaluation.py           # Model evaluation utilities
├── train.py               # Main orchestration script (single building)
└── train_pooled.py        # Pooled training script (multiple buildings)
```

## Workflow Steps

The XGBoost modeling workflow consists of 7 main steps, orchestrated by the `train.py` script:

### 1. Data Loading & Preprocessing

**Module**: `data_preprocessing.py`

**Key Functions**:
- `preprocess_data_building()`: Main preprocessing pipeline
- `load_building_data()`: Loads and processes building cooling load data
- `load_weather_data()`: Loads and processes Hong Kong weather data
- `load_holiday_data()`: Loads public holiday information
- `merge_data()`: Merges all data sources on common timestamps

**Process**:
1. **Building Data**: Loads cooling load data from `data/cooling_load_calculated/Building_X_summary_table.csv`
   - Converts timestamps to datetime format
   - Sums individual chiller cooling loads to create `total_cooling_load`
   - Resamples to hourly frequency

2. **Weather Data**: Processes Hong Kong Observatory data
   - Air temperature from King's Park station
   - Humidity measurements
   - Solar radiation (insolation) data
   - Aligns timestamps across all weather sources
   - Resamples to hourly frequency using mean aggregation

3. **Holiday Data**: Processes public holiday calendar
   - Creates binary `is_public_holiday` flag
   - Resamples to hourly frequency with forward fill

4. **Data Merging**: Combines all data sources
   - Left join on building data timestamps
   - Forward/backward fill for missing weather data
   - Filters for 2024 data (training period)

**Outputs**:
- Merged DataFrame with hourly timestamps as index
- Columns: `total_cooling_load`, weather features, `is_public_holiday`
- Preprocessed data saved to `results/xgboost/preprocessed_building_X_data.csv`

### 2. Feature Engineering

**Module**: `feature_engineering.py`

**Key Function**: `engineer_features()`

**Feature Categories**:

1. **Time Features**:
   - `hour_of_day`, `day_of_week`, `month`, `day_of_year`, `week_of_year`
   - `is_weekend` (categorical)
   - Cyclical encodings: `hour_sin/cos`, `month_sin/cos`, `day_of_week_sin/cos`

2. **Lag Features** (target variable):
   - `total_cooling_load_lag_1h` to `total_cooling_load_lag_24h`
   - `total_cooling_load_lag_48h`, `total_cooling_load_lag_168h` (1 week)

3. **Rolling Statistics** (target variable):
   - Rolling means: 3h, 6h, 12h, 24h, 48h, 168h windows
   - Rolling standard deviations: 24h, 168h windows
   - All shifted by 1 hour to prevent data leakage

4. **Weather Features & Interactions**:
   - Squared terms: `temperature_sq`, `humidity_sq`, `solar_radiation_sq`
   - Interaction terms: `temp_x_humidity`, `solar_radiation_x_hour`
   - Lagged weather features: 1h, 3h, 6h, 12h, 24h lags

5. **Holiday Encoding**:
   - Binary `is_public_holiday` flag
   - `days_since_holiday`, `days_until_holiday`

**Data Leakage Prevention**:
- All rolling windows and lags use only past data
- Features are shifted appropriately to ensure no future information leaks

### 3. Train/Test Split

**Strategy**: Time-based split
- **Training**: All data before 2024-12-01 00:00:00
- **Test**: December 2024 (2024-12-01 to 2024-12-31)
- **Prediction Target**: January 2025 (for competition submission)

**Data Cleaning**:
- Drops rows with NaN values (introduced by lag/rolling features)
- Ensures temporal ordering is maintained

### 4. Feature/Target Preparation

**Target Variable**: `total_cooling_load`
**Features**: All engineered features except the target variable

**Validation**:
- Checks for data leakage in feature engineering
- Ensures no future information in training features

### 5. Cross-Validation & Hyperparameter Tuning

**Module**: `modeling.py`

**Key Function**: `tune_hyperparameters_xgboost()`

**Cross-Validation Strategy**:
- **Method**: TimeSeriesSplit (5 folds)
- **Test Size**: 7 × 24 = 168 hours (1 week per fold)
- **Ensures**: Temporal ordering and no data leakage

**Hyperparameter Grid**:
```python
{
    "max_depth": [3, 5],
    "eta": [0.1, 0.05],
    "subsample": [0.8],
    "colsample_bytree": [0.8]
}
```

**Fixed Parameters**:
```python
{
    "objective": "reg:squarederror",
    "eval_metric": "rmse",
    "seed": 42,
    "tree_method": "hist"
}
```

**Evaluation Metric**: NRMSE (Normalized Root Mean Square Error)
- Formula: `RMSE / (y_max - y_min)`
- Allows comparison across different scales

**Process**:
1. Grid search over parameter combinations
2. For each combination, perform TimeSeriesSplit CV
3. Train XGBoost model on each fold with early stopping
4. Calculate NRMSE on validation sets
5. Select parameters with lowest average NRMSE

### 6. Final Model Training

**Strategy**: Train on full training data with validation split

**Validation Split**:
- Uses last 14 days (336 hours) of training data for validation
- Enables early stopping to prevent overfitting

**Training Parameters**:
- **num_boost_round**: 1000 (maximum)
- **early_stopping_rounds**: 50
- **verbose_eval**: 100

**Model Persistence**:
- Saves trained model to `results/xgboost/building_X_xgb_model.json`
- Saves final training features for reproducibility

### 7. Walk-Forward Prediction & Evaluation

**Module**: `evaluation.py`

**Strategy**: Walk-forward prediction to prevent data leakage

**Process**:
1. **Initialize**: Historical data buffer (last 200 rows before test period)
2. **For each test timestamp**:
   - Use historical data to engineer features
   - Make prediction for current timestamp
   - Add prediction to history buffer (simulates real-time scenario)
   - Update buffer with new "observed" data

**Evaluation Metrics**:
- **NRMSE**: Primary competition metric
- **Visualization**: Time series plots showing train/test/predictions

**Outputs**:
- Test predictions saved to `results/xgboost/test_predictions.csv`
- Performance metrics logged and saved
- Visualization plots for model assessment

## Key Design Principles

### 1. Data Leakage Prevention
- All features use only past information
- Rolling windows and lags properly shifted
- Walk-forward prediction simulates real deployment

### 2. Time-Series Aware Validation
- TimeSeriesSplit respects temporal ordering
- No random shuffling of time-dependent data
- Proper train/validation/test splits

### 3. Robust Feature Engineering
- Cyclical encoding for periodic features
- Multiple time horizons for lag/rolling features
- Weather interaction terms capture domain knowledge

### 4. Reproducibility
- Fixed random seeds throughout pipeline
- Comprehensive logging of all steps
- Model and data persistence for reproducibility

### 5. Scalability
- Modular design allows easy extension to multiple buildings
- Configuration-driven hyperparameter tuning
- Efficient memory usage for large datasets

## Configuration Options

The workflow accepts a configuration dictionary with the following options:

```python
config = {
    "param_grid": {
        "max_depth": [3, 5, 7],
        "eta": [0.01, 0.05, 0.1],
        "subsample": [0.8, 0.9],
        "colsample_bytree": [0.8, 0.9]
    },
    "default_params": {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "seed": 42,
        "tree_method": "hist"
    },
    "final_val_days": 14,  # Days for final validation split
    "model_dir": "results/xgboost/",
    "output_dir": "results/xgboost/"
}
```

## File Dependencies

### Input Files
- `data/cooling_load_calculated/Building_X_summary_table.csv`
- `data/hk_weather/air_temp_consolidated.csv`
- `data/hk_weather/humidity_consolidated.csv`
- `data/hk_weather/insolation_consolidated.csv`
- `data/public_holidays_calendar.csv`

### Output Files
- `results/xgboost/preprocessed_building_X_data.csv`
- `results/xgboost/building_X_xgb_model.json`
- `results/xgboost/test_predictions.csv`
- `results/xgboost/train_data.csv`
- `xgboost_training.log`

## Usage Example

```python
from src.xgboost.train import main

config = {
    "param_grid": {
        "max_depth": [3, 5],
        "eta": [0.1, 0.05],
        "subsample": [0.8],
        "colsample_bytree": [0.8]
    },
    "final_val_days": 14
}

main(config)
```

## Extensions for Multiple Buildings

The workflow can be extended for multiple buildings using `train_pooled.py`:
- Loads data from multiple buildings (A, B, C, D)
- Pools data for joint training
- Enables transfer learning between buildings
- Useful when individual building data is limited

## Performance Considerations

1. **Memory Usage**: Large weather datasets may require chunked processing
2. **Computation Time**: Hyperparameter tuning can be time-intensive
3. **Feature Selection**: Consider feature importance analysis for optimization
4. **Early Stopping**: Prevents overfitting and reduces training time

## Future Improvements

1. **Advanced Feature Engineering**:
   - Fourier transform features for seasonality
   - Weather forecast integration
   - Building-specific operational features

2. **Model Ensemble**:
   - Combine multiple XGBoost models
   - Blend with other algorithms (LSTM, Prophet)

3. **Automated Feature Selection**:
   - Recursive feature elimination
   - Feature importance thresholding

4. **Online Learning**:
   - Incremental model updates
   - Adaptive hyperparameter tuning

## Troubleshooting

### Common Issues

1. **Missing Weather Data**: Check date ranges and station availability
2. **Memory Errors**: Reduce buffer size or use data chunking
3. **Poor Performance**: Verify feature engineering and cross-validation setup
4. **Data Leakage**: Ensure all features use only past information

### Debugging Tips

1. Check log files for detailed execution traces
2. Verify data shapes and types at each step
3. Plot time series to identify data quality issues
4. Compare cross-validation and test performance for overfitting

---

This documentation provides a comprehensive overview of the XGBoost cooling load prediction workflow. For specific implementation details, refer to the individual module files and their inline documentation.
