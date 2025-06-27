# XGBoost Model Training and Blending Strategy

1. Train an xgboost model on the Building Data Genome Project 2 dataset. This dataset has 3 weather variables and cooling load data. Then, continue training on Building A and B, also using the 3 weather variables.
2. Train an xgboost model on Building A and B data. I will use 5 weather variables (including the 3 from step 1), a calendar of public holidays, and a prediction from the TimeGPT API as additional features for feature engineering.
3. Use both xgboost models on building A, and use cross-validation to find the optimal blend.
4. Use both xgboost models on building B, and use cross-validation to find the optimal blend.
5. Train both models on building C, then use cross-validation to find the optimal blend.
6. Train both models on building D, then use cross-validation to find the optimal blend.