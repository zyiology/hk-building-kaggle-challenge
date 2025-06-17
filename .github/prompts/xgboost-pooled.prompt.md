Plan for XGBoost Pooled Model Training and Prediction

Phase 1: Data Preparation & Consolidated Feature Engineering
Load Data for All Buildings:
Load Building_A_summary_table.csv, Building_B_summary_table.csv.
Load equivalent summary tables for Building C and Building D.
Action: Load and identify data from multiple buildings.
Add building_id:
When loading/preprocessing, add a building_id column (e.g., 'A', 'B', 'C', 'D') to each respective DataFrame before concatenation.
This building_id should be treated as a categorical feature by XGBoost.
Concatenate Data (Strategically):
Create a combined DataFrame for Buildings A and B (df_AB).
Keep data for C (df_C) and D (df_D) separate for now.
Feature Engineering (feature_engineering.py):
Important: Your current engineer_features function calculates lags and rolling means on total_cooling_load.
For the base model (A+B): Apply engineer_features to df_AB. The building_id feature should be present before this step if you want the model to potentially use it, but target-based lags will be computed on the combined A+B target.
Alternatively, and perhaps better for target-derived features: apply engineer_features separately to df_A and df_B, then concatenate the resulting feature DataFrames. This ensures target lags/rolling means are strictly building-specific. Then add the building_id categorical feature. This is generally safer.
For C and D: Apply engineer_features separately to df_C and df_D.
Ensure all engineered DataFrames (X_AB, y_AB, X_C, y_C, X_D, y_D) have the exact same feature columns (except building_id if added after feature engineering). building_id must be turned into a categorical type.

Phase 2: Base Model Training (on A+B)
Prepare Data:
X_train_base = X_AB, y_train_base = y_AB.
Make sure building_id is a column in X_train_base and is of category dtype for XGBoost's enable_categorical=True to work.
Hyperparameter Tuning (for Base Model):
Use modeling.tune_hyperparameters_xgboost with X_train_base, y_train_base.
The TimeSeriesSplit should respect building boundaries if you engineered features separately and then concatenated. If A and B data are interleaved by time, standard TimeSeriesSplit is okay. If they are distinct blocks, you might need a custom CV that ensures splits are sensible. For simplicity, assume standard TimeSeriesSplit on X_AB is acceptable if building_id is a feature.
This will give you best_params_base.
Train Full Base Model:
Train a model on all of X_train_base, y_train_base using best_params_base.
Split off a validation set from the end of X_AB for early stopping, similar to your current train.py (Step 6).
base_model = xgb.train(...)
Save this base_model (e.g., base_model.json).

Phase 3: Fine-tuning for Building C (and D separately)
For Building C:
Load Data: X_C_feat, y_C_feat (output of engineer_features on Building C's 1-month data).
Prepare Fine-tuning Data:
X_train_C_ft = X_C_feat, y_train_C_ft = y_C_feat.
Crucial: Create a small validation set from Building C's data for early stopping during fine-tuning. E.g., use the last week of C's month as validation (X_val_C_ft, y_val_C_ft), and the first 3 weeks as training.
Fine-tuning Parameters:
Start with best_params_base.
Reduce learning rate (eta): e.g., eta_ft = best_params_base['eta'] * 0.1 or a small fixed value like 0.01.
Set num_boost_round for fine-tuning to a moderate number (e.g., 100-200), as you don't want to overfit to the small C dataset. Early stopping is key.
For Building D:
Repeat the same fine-tuning process as for Building C, using Building D's data and saving model_D_finetuned.json.

Phase 4: Prediction and Evaluation
For Buildings A & B: Use the base_model for predictions (or retrain separate A and B models if performance is better, but the idea is to see if a pooled A+B model is good).
For Building C: Use model_C_finetuned for predictions. The walk-forward prediction logic in your train.py needs to use this model and feature engineering specific to C's new data points.
For Building D: Use model_D_finetuned.
For each building, generate predictions for the specified future dates (e.g., 1/1/2025 to 30/1/2025 for A & B, and 1/6/2024 to 30/6/2024 for C & D).
Save predictions in the required format (building_id, prediction_time, predicted_load) for submission.