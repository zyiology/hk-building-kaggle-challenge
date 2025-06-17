# import pandas as pd
# import yaml  # For configuration management

from src import (
    data_processing_a,
    # feature_engineering_a,
    model_training_a,
    model_evaluation_a,
    reporting_a,
)

from pathlib import Path


def main():
    """
    Orchestrates the autoregressive modeling pipeline for Building A.
    """
    # --- Configuration ---
    # Consider loading configurations from a YAML file
    config = {
        "data_path": "data/zero_padded/Building_A_summary_table.csv",  # Example path
        "target_building": "A",
        "feature_selection_keywords": ["CHWFWR", "CHWSWT", "CHWRWT"],
        "missing_value_strategy": "forward-fill",  # or "interpolation"
        "outlier_method": "iqr",  # or "z-score"
        "test_size": 0.15,
        "validation_size": 0.15,  # or handle via CV in training
        "random_seed": 42,
        "models_to_run": [
            "xgboost"
        ],  # "gru", "arima", "prophet""linear_ar","var", "lstm"
        "evaluation_metrics": ["nrmse", "mae", "mape"],
        "output_dir": "results/building_a_autoregressive",
        # Add more specific model hyperparameters, lag orders etc. here or in a separate config
    }

    print("Starting Autoregressive Modeling for Building A...")

    # --- 1. Data Loading and Initial Preparation ---
    print("Step 1: Loading and Initial Data Preparation...")
    raw_data = data_processing_a.load_data(config["data_path"])
    processed_data = data_processing_a.initial_preprocess(
        raw_data,
        feature_keywords=config["feature_selection_keywords"],
        missing_value_strategy=config["missing_value_strategy"],
        outlier_method=config["outlier_method"],
    )
    print(f"Initial processed data shape: {processed_data.shape}")

    # --- 2. Feature Engineering ---
    # print("\nStep 2: Feature Engineering...")
    # engineered_features = feature_engineering_a.create_derived_features(
    #     processed_data.copy()
    # )
    # # stationarity_results = feature_engineering_a.check_and_apply_stationarity(engineered_features) # Implement this
    # # scaled_features, scalers = feature_engineering_a.scale_features(stationarity_results) # Implement this
    # # For now, let's assume engineered_features is ready for modeling
    # final_features = engineered_features  # Replace with scaled_features later

    # skip feature engineering for now
    final_features = processed_data.copy()

    # save final features to CSV for reference
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    final_features.to_csv(output_dir / "final_features.csv", index=True)

    # --- 3. Data Splitting ---
    print("\nStep 3: Data Splitting...")
    # This needs to be time-series aware
    train_data, val_data, test_data = data_processing_a.time_series_split(
        final_features,
        test_size=config["test_size"],
        validation_size=config["validation_size"],  # if not using CV within models
    )

    if val_data is None:
        raise ValueError(
            "Validation data is None. Check your data splitting parameters."
        )
    print(
        f"Train shape: {train_data.shape}, Validation shape: {val_data.shape}, Test shape: {test_data.shape}"
    )

    # --- 4. Model Training & Prediction ---
    print("\nStep 4: Model Training and Prediction...")
    all_model_results = {}
    for model_name in config["models_to_run"]:
        print(f"  Training {model_name}...")
        if model_name == "var":
            predictions, model_info = model_training_a.train_var(train_data, val_data)
        elif model_name == "xgboost":
            predictions, model_info = model_training_a.train_xgboost(
                train_data, val_data
            )
        else:
            print(f"    Model {model_name} not implemented yet.")
            continue

        all_model_results[model_name] = {
            "predictions": predictions,
            "model_info": model_info,
            "actuals": val_data,  # or test_data
        }
        print(f"  Finished {model_name}.")

    # --- 5. Model Evaluation ---
    print("\nStep 5: Model Evaluation...")
    evaluation_summary = {}
    for model_name, results in all_model_results.items():
        print(f"  Evaluating {model_name}...")
        metrics = model_evaluation_a.evaluate_predictions(
            results["actuals"],
            results["predictions"],
            metrics_list=config["evaluation_metrics"],
        )
        evaluation_summary[model_name] = metrics
        # residual_analysis_results = model_evaluation_a.analyze_residuals(results["actuals"], results["predictions"])
        # feature_importance = model_evaluation_a.get_feature_importance(results["model_info"], model_name)
        print(f"    Metrics for {model_name}: {metrics}")

    # --- 6. Reporting ---
    print("\nStep 6: Generating Reports...")
    reporting_a.generate_performance_summary_table(
        evaluation_summary, config["output_dir"]
    )
    for model_name, results in all_model_results.items():
        reporting_a.plot_predictions_vs_actuals(
            results["actuals"], results["predictions"], model_name, config["output_dir"]
        )
        # reporting_a.plot_residuals(results["actuals"], results["predictions"], model_name, config["output_dir"])

    reporting_a.document_run_details(config, evaluation_summary, config["output_dir"])
    print(f"\nModeling complete. Results saved to {config['output_dir']}")


if __name__ == "__main__":
    main()
