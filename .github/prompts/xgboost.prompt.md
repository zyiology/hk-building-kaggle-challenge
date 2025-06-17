Outline for a Python script to build, validate and test an XGBoost/LightGBM cooling‐load forecaster for Building A.
---

## 1. Project structure

```
project/
│
├── data/
│   ├── cooling_load_calculated/
│   │   └── BuildingA_summary_table.csv
│   ├── weather_2024.csv
│   ├── weather_jan2025.csv
│   └── holidays.csv
│
├── notebooks/              ← optional EDA notebooks
│
└── src/
    └── xgboost
        ├── data_preprocessing.py
        ├── feature_engineering.py
        ├── modeling.py
        ├── evaluation.py
        └── train.py            ← orchestration script
```

---

## 2. data\_preprocessing.py

1. **Load CSVs**

   * Read Building A cooling‐load (`CHR-*-cooling_load`) at its native interval (e.g. 15 min).
   * Read weather files, concatenate 2024+Jan 2025, parse timestamps.
   * Read holiday calendar, create a date‐indexed flag.

2. **Resampling & alignment**

   * Resample all series to a common grid (e.g. hourly), aggregating weather to mean/max/min as needed.
   * Forward/backward fill small gaps; drop if too large.

3. **Merge**

   * Join cooling‐load, weather and holiday flag into one DataFrame with datetime index.

---

## 3. feature\_engineering.py

1. **Time features**

   * Hour of day, day of week, month, is\_weekend flag, etc.

2. **Lag features**

   * Cooling load lags: 1h, 24h, 168h (week), etc.

3. **Rolling statistics**

   * Rolling mean/std of cooling load over past 3, 6, 24 h.

4. **Weather interactions**

   * e.g. temperature × humidity, solar\_insolation × hour.

5. **Holiday encoding**

   * Binary holiday flag, maybe holiday+adjacent days.

6. **Feature selection**

   * Optionally drop highly collinear features or use model‐based selection later.

---

## 4. modeling.py

1. **Dataset wrapper**

   * Function to slice features/targets for a given prediction horizon (e.g. one-day ahead: use data up to t to predict load at t+24).

2. **TimeSeries cross-validation**

   * Use `sklearn.model_selection.TimeSeriesSplit` with e.g. 5 splits, expanding window.

3. **Model training function**

   ```python
   def train_model(X, y, params, train_idx, valid_idx):
       dtrain = xgb.DMatrix(X.iloc[train_idx], label=y.iloc[train_idx])
       dvalid = xgb.DMatrix(X.iloc[valid_idx], label=y.iloc[valid_idx])
       model = xgb.train(params, dtrain, 
                         evals=[(dtrain,'train'),(dvalid,'valid')],
                         early_stopping_rounds=50, verbose_eval=10)
       return model
   ```

4. **Hyperparameter tuning**

   * Simple grid/random search over `max_depth`, `eta`, `subsample`, etc., optimizing validation NRMSE.

---

## 5. evaluation.py

1. **NRMSE computation**

   ```python
   def nrmse(y_true, y_pred):
       return np.sqrt(np.mean((y_true-y_pred)**2)) / (y_true.max() - y_true.min())
   ```

2. **Aggregate CV scores**

   * Report mean ± std of NRMSE across folds.

3. **Final test evaluation**

   * Retrain best model on all data up to `2024-12-01` (if last month reserved), then predict December and compute NRMSE.

---

## 6. train.py (orchestration)

1. **Parse arguments** (e.g. building ID, model type, hyperparameter config file).
2. **Call preprocessing** → get merged DataFrame.
3. **Call feature engineering** → `X, y`.
4. **Split**

   * `train_full = data[:’2024-12-01’]`,
   * `test = data[’2024-12-01’:’2024-12-31’]`.
5. **Cross‐validate** to pick best hyperparameters.
6. **Retrain on `train_full`**.
7. **Predict on `test`**, compute & log final NRMSE.
8. **Save**

   * Model artifact (`.json` or pickle),
   * Test predictions to `test_predictions.csv`.

---

## 7. (Optional) extensions

* **Multi-task / transfer learning**: wrap buildings A+B in a single dataset with a “building” categorical feature.
* **LightGBM variant**: swap XGBoost API calls for `lgb.Dataset` and `lgb.train`.
* **Forecast horizon >1 day**: build direct‐multi-horizon or recursive framework.
* **Feature importance & SHAP**: inspect drivers of cooling load.

---

You now have a clear roadmap. In your first pass, focus on being able to train a one-day-ahead XGBoost with simple lag and weather features. Once that baseline works, iterate on more sophisticated CV, feature sets, and multi-building approaches. Good luck!
