import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
# from sklearn.metrics import mean_absolute_error # Handled in evaluate_nhits_kaggle
from src.kaggle_nhits.data_processing_kaggle_nhits import load_all_buildings_for_nhits
import logging
from sklearn.model_selection import train_test_split
from pathlib import Path
import pickle
from src.kaggle_nhits.evaluate_nhits_kaggle import evaluate_model_on_set, plot_forecasts_for_meter
from src.config import Config
# import pytorch_lightning # Not directly used, managed by NeuralForecast

# --- Configuration ---
# Paths are now sourced from Config object

# --- Logging Setup ---
# Create a unique log file for each run
timestamp_str = pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')
log_filename = f"train_nhits_kaggle_{timestamp_str}.log"
log_filepath = Config.PROJECT_ROOT / "logs" / "kaggle_nhits" / log_filename
log_filepath.parent.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_filepath),
        logging.StreamHandler(), # Also print to console
    ],
)
logger = logging.getLogger(__name__)

# --- Helper Functions ---

# load_ids_to_skip might not be needed for Kaggle, or adapted if some buildings are problematic.
# For now, it's removed. If needed later, it can be reinstated.

def prepare_data_splits_kaggle(
    raw_df: pd.DataFrame, # Expects columns: unique_id, ds, y, and weather features
    horizon: int,
    input_size: int,
    generalization_ratio: float = 0.1, # Proportion of unique_ids for generalization set
    use_static_exogenous: bool = True,
) -> (
    None
    | tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]
    ]
):
    """
    Prepares training, testing, and generalization data splits for Kaggle NHiTS.

    It takes the raw DataFrame (output of `load_all_buildings_for_nhits`),
    splits unique series IDs (buildings) into main and generalization sets.
    For each series, it splits data into a training part and a test part (the last `horizon` points).
    Optionally creates static exogenous features by one-hot encoding `unique_id`.

    Args:
        raw_df (pd.DataFrame): Input DataFrame with `unique_id`, `ds`, `y`, and weather columns.
        horizon (int): The forecast horizon. Length of the test set for each series.
        input_size (int): The length of the historical window for the model.
        generalization_ratio (float): Proportion of unique_ids to hold out for a generalization set.
        use_static_exogenous (bool): If True, creates one-hot encoded `unique_id` as static features.

    Returns:
        tuple | None: A tuple containing:
            - final_train_df (pd.DataFrame): Concatenated training data for main series.
            - final_test_df (pd.DataFrame): Concatenated test data for main series.
            - final_gen_train_df (pd.DataFrame): Training data for generalization series.
            - final_gen_test_df (pd.DataFrame): Test data for generalization series.
            - static_df_all (pd.DataFrame): DataFrame of static features, indexed by `unique_id`.
            - static_features_list (list[str]): List of names of the static feature columns.
        Returns None if no data can be processed.
    """
    logger.info("Preparing data splits for Kaggle NHiTS...")

    data_df = raw_df.copy()
    all_unique_ids = data_df["unique_id"].unique()
    logger.info(f"Total unique IDs (buildings): {len(all_unique_ids)}")

    if not all_unique_ids.size:
        logger.error("No unique IDs found in the raw DataFrame. Cannot proceed.")
        return None

    static_features_list = []
    static_df_all = pd.DataFrame({"unique_id": all_unique_ids})

    if use_static_exogenous:
        # Create one-hot encoded features for building IDs
        for building_id_val in all_unique_ids:
            static_df_all[f"bldg_{building_id_val}"] = (static_df_all["unique_id"] == building_id_val).astype(int)
            static_features_list.append(f"bldg_{building_id_val}")
        logger.info(f"Created static features (one-hot encoded building IDs): {static_features_list}")

    static_df_all.set_index("unique_id", inplace=True)

    # Split unique_ids for main training/testing and generalization set
    if len(all_unique_ids) > 1 and generalization_ratio > 0:
        main_ids, generalization_ids = train_test_split(
            all_unique_ids,
            test_size=generalization_ratio,
            random_state=Config.NHITS_MODEL_CONFIG.get("random_seed", 42), # Use seed from model config
        )
        logger.info(f"Main set IDs: {len(main_ids)}, Generalization set IDs: {len(generalization_ids)}")
    else: # Not enough IDs to split, or ratio is 0
        main_ids = all_unique_ids
        generalization_ids = []
        logger.info(f"Using all {len(main_ids)} IDs for the main set. No generalization set created.")


    train_dfs, test_dfs = [], []
    gen_train_dfs, gen_test_dfs = [], [] # For generalization set

    def process_ids_for_split(ids_list, target_train_list, target_test_list, set_name_log=""):
        for uid in ids_list:
            meter_df = data_df[data_df["unique_id"] == uid].sort_values("ds")

            # Check minimum length for at least one training window and one test window
            min_len_needed = horizon + input_size
            if len(meter_df) < min_len_needed:
                logger.warning(
                    f"Skipping ID {uid} for {set_name_log}: not enough data points ({len(meter_df)}) "
                    f"for horizon {horizon} and input_size {input_size}. Min needed: {min_len_needed}."
                )
                continue

            # Test set is the last 'horizon' points
            test_df_meter = meter_df.tail(horizon)
            # Training set is everything before the test set
            train_df_meter = meter_df.iloc[:-horizon]

            if len(train_df_meter) >= input_size: # Ensure training part is long enough for one input window
                target_train_list.append(train_df_meter)
                target_test_list.append(test_df_meter)
            else:
                logger.warning(
                    f"Skipping ID {uid} for {set_name_log} training: train part too short ({len(train_df_meter)}) "
                    f"for input_size {input_size} after reserving test set."
                )

    process_ids_for_split(main_ids, train_dfs, test_dfs, "Main Set")
    if generalization_ids:
        process_ids_for_split(generalization_ids, gen_train_dfs, gen_test_dfs, "Generalization Set")

    final_train_df = pd.concat(train_dfs, ignore_index=True) if train_dfs else pd.DataFrame()
    final_test_df = pd.concat(test_dfs, ignore_index=True) if test_dfs else pd.DataFrame()
    final_gen_train_df = pd.concat(gen_train_dfs, ignore_index=True) if gen_train_dfs else pd.DataFrame()
    final_gen_test_df = pd.concat(gen_test_dfs, ignore_index=True) if gen_test_dfs else pd.DataFrame()

    def log_df_stats(df, name):
        if not df.empty:
            logger.info(
                f"{name} set size: {len(df)} rows from "
                f"{df['unique_id'].nunique()} series."
            )
        else:
            logger.info(f"{name} set is empty.")

    log_df_stats(final_train_df, "Training")
    log_df_stats(final_test_df, "Test")
    log_df_stats(final_gen_train_df, "Generalization Train")
    log_df_stats(final_gen_test_df, "Generalization Test")

    if final_train_df.empty:
        logger.error("Training DataFrame is empty after splitting. Cannot proceed.")
        return None

    return (
        final_train_df,
        final_test_df,
        final_gen_train_df,
        final_gen_test_df,
        static_df_all, # Contains all unique_ids, even those not making it into splits
        static_features_list, # List of column names for static features
    )


def train_nhits_model(
    train_df: pd.DataFrame,
    static_df: pd.DataFrame, # DataFrame with static features, indexed by unique_id
    stat_exog_list: list[str],  # List of static feature column names
    futr_exog_list: list[str],  # List of future exogenous feature column names
    model_config: dict,
    horizon: int,
    input_size: int,
    val_size_for_fit: int, # Number of validation periods (each of length 'horizon')
) -> NeuralForecast:
    """
    Initializes, trains, and returns the NHiTS model using NeuralForecast.

    Args:
        train_df (pd.DataFrame): DataFrame for training. Must include `unique_id`, `ds`, `y`,
                                 and any future exogenous feature columns.
        static_df (pd.DataFrame): DataFrame with static exogenous features, indexed by `unique_id`.
                                  Can be None or empty if no static features are used.
        stat_exog_list (list[str]): List of column names in `static_df` to be used as static features.
        futr_exog_list (list[str]): List of column names in `train_df` to be used as future exogenous features.
        model_config (dict): Dictionary of hyperparameters for the NHiTS model.
        horizon (int): Forecast horizon.
        input_size (int): Model input window size.
        val_size_for_fit (int): Number of validation periods (each of length `horizon`) to use from
                                the end of `train_df` for validation during fitting.

    Returns:
        NeuralForecast: The trained NeuralForecast object containing the NHiTS model.
    """
    logger.info("Initializing and training NHITS model for Kaggle...")

    model = NHITS(
        h=horizon,
        input_size=input_size,
        futr_exog_list=futr_exog_list,
        stat_exog_list=stat_exog_list if stat_exog_list else None, # Pass None if empty
        **model_config,
    )

    nf = NeuralForecast(models=[model], freq="h") # Assuming hourly frequency from data processing

    # Filter static_df to include only unique_ids present in train_df if static_df is not empty
    # NeuralForecast handles this internally but explicit filtering is safer.
    if not static_df.empty and stat_exog_list:
        train_ids = train_df["unique_id"].unique()
        static_df_for_fit = static_df[static_df.index.isin(train_ids)]
        if static_df_for_fit.empty and not train_df.empty:
             logger.warning("Static DF became empty after filtering for training IDs, but training data exists. Check IDs.")
    else:
        static_df_for_fit = None # Pass None if no static features are used or static_df is empty

    logger.info(f"Fitting model. Train DF shape: {train_df.shape}. Val size (periods): {val_size_for_fit}")
    if static_df_for_fit is not None:
        logger.info(f"Static DF for fit shape: {static_df_for_fit.shape}")

    nf.fit(
        df=train_df,
        static_df=static_df_for_fit,
        val_size=val_size_for_fit, # val_size is number of validation splits of length h
        # verbose=True # verbose is not a direct param for fit, controlled by pl.Trainer flags in model_config
    )
    logger.info("Model training complete.")
    return nf


# --- Main Orchestration ---
def main():
    logger.info("--- Starting NHiTS Kaggle Training Script ---")
    sns.set_style("whitegrid")

    # 1. Load initial data
    logger.info("Loading and preprocessing Kaggle data for NHiTS...")
    # This function should return a df with unique_id, ds, y, and all weather columns from Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS
    raw_kaggle_df = load_all_buildings_for_nhits()

    if raw_kaggle_df is None or raw_kaggle_df.empty:
        logger.error("Preprocessing returned an empty or None DataFrame. Exiting.")
        return

    # Define paths for this Kaggle NHiTS run
    splits_save_path = Config.NHITS_KAGGLE_DATA_SPLITS_PKL_PATH
    model_save_path = Config.NHITS_KAGGLE_MODEL_SAVE_PATH
    static_df_save_path = Config.NHITS_KAGGLE_STATIC_DF_CSV_PATH
    results_fig_dir = Config.NHITS_KAGGLE_RESULTS_DIR

    # Ensure directories exist
    splits_save_path.parent.mkdir(parents=True, exist_ok=True)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)
    static_df_save_path.parent.mkdir(parents=True, exist_ok=True)
    results_fig_dir.mkdir(parents=True, exist_ok=True)


    if Config.FORCE_OVERRIDE or not splits_save_path.exists():
        logger.info("Preparing new data splits...")
        # 2. Prepare data splits and static features
        data_splits_tuple = prepare_data_splits_kaggle(
            raw_kaggle_df,
            horizon=Config.HORIZON,
            input_size=Config.INPUT_SIZE,
            generalization_ratio=Config.GENERALIZATION_SET_RATIO,
            use_static_exogenous=True # Decide if to use building IDs as static features
        )

        if data_splits_tuple is None:
            logger.error("Data splits preparation failed. Exiting.")
            return

        with open(splits_save_path, "wb") as f:
            pickle.dump(data_splits_tuple, f)
        logger.info(f"Data splits saved to {splits_save_path}")
    else:
        logger.info(f"Loading existing data splits from {splits_save_path}...")
        with open(splits_save_path, "rb") as f:
            data_splits_tuple = pickle.load(f)

    if not isinstance(data_splits_tuple, tuple) or len(data_splits_tuple) != 6:
        logger.error(f"Loaded data splits from {splits_save_path} are not in the expected format (tuple of 6 elements).")
        return

    train_df, test_df, gen_train_df, gen_test_df, static_df_all, static_features_list = data_splits_tuple

    # Validate splits
    if train_df.empty:
        logger.error("No training data available after splitting. Exiting.")
        return
    if test_df.empty: # Test df might be empty if all series were too short, allow continuation for now if train_df exists.
        logger.warning("Test data is empty. Evaluation on test set will be skipped.")
    if static_features_list and static_df_all.empty : # If we intend to use static features, static_df_all should not be empty
        logger.error("Static features list is populated, but static_df_all is empty. Exiting.")
        return


    # 3. Train the model
    # val_size for nf.fit is number of validation periods, each of length H.
    # E.g., if H=24, val_size=1 means last 24 periods of train_df are used for validation.
    nf_model = train_nhits_model(
        train_df=train_df,
        static_df=static_df_all,
        stat_exog_list=static_features_list,
        futr_exog_list=Config.EXO_WEATHER_COLUMNS_KAGGLE_NHITS,
        model_config=Config.NHITS_MODEL_CONFIG,
        horizon=Config.HORIZON,
        input_size=Config.INPUT_SIZE,
        val_size_for_fit=1 # Use 1 validation period of length H. Adjust if needed.
    )

    # 4. Evaluate on the main test set
    if not test_df.empty:
        logger.info("Evaluating model on the main test set...")
        eval_df_test, mae_test = evaluate_model_on_set(
            nf_model=nf_model,
            static_df=static_df_all, # Full static_df, nf_model.predict will filter
            ground_truth_df=test_df, # This is Y_test_df in neuralforecast terms
            set_name="Test Set",
            history_df=train_df, # This is X_test_df in neuralforecast terms (history leading up to Y_test_df)
        )
    else:
        logger.info("Skipping evaluation on main test set as it's empty.")
        eval_df_test = pd.DataFrame()


    # 5. Save the trained model and static features
    logger.info(f"Saving model to {model_save_path}...")
    nf_model.save(str(model_save_path)) # nf_model.save expects a string path

    if not static_df_all.empty:
        logger.info(f"Saving static features DataFrame to {static_df_save_path}...")
        static_df_all.to_csv(static_df_save_path)


    # 6. Plot results for the main test set
    if not eval_df_test.empty:
        logger.info("Plotting results for the main test set...")
        for uid in eval_df_test["unique_id"].unique():
            # History for plotting: from train_df, the part corresponding to this uid
            # The actual history used for prediction by evaluate_model_on_set is more complex (input_size window)
            # For plotting, we usually show the train_df part that precedes test_df for that uid.
            history_plot_data = train_df[train_df["unique_id"] == uid]
            eval_plot_data = eval_df_test[eval_df_test["unique_id"] == uid]

            if not history_plot_data.empty and not eval_plot_data.empty:
                plot_forecasts_for_meter(
                    history_plot_data,
                    eval_plot_data,
                    uid,
                    results_fig_dir, # Use specific results dir for Kaggle NHiTS
                    "Test Set Forecast",
                )
            else:
                logger.warning(
                    f"Skipping plot for meter {uid} in test set due to missing history or eval data for plotting."
                )

    # 7. Evaluate on the generalization set (if it exists)
    if not gen_train_df.empty and not gen_test_df.empty:
        logger.info("\n--- Evaluating generalization on new time series (buildings) ---")
        eval_df_gen, mae_gen = evaluate_model_on_set(
            nf_model,
            static_df_all,
            gen_test_df, # Y_test_df for generalization
            "Generalization Set",
            history_df=gen_train_df, # X_test_df for generalization
        )

        # 8. Plot results for the generalization set
        if not eval_df_gen.empty:
            logger.info("Plotting results for the generalization set...")
            for uid in eval_df_gen["unique_id"].unique():
                history_plot_data = gen_train_df[gen_train_df["unique_id"] == uid]
                eval_plot_data = eval_df_gen[eval_df_gen["unique_id"] == uid]

                if not history_plot_data.empty and not eval_plot_data.empty:
                    plot_forecasts_for_meter(
                        history_plot_data,
                        eval_plot_data,
                        uid,
                        results_fig_dir,
                        "Generalization Set Forecast",
                    )
                else:
                    logger.warning(
                        f"Skipping plot for meter {uid} in generalization set due to missing history or eval data for plotting."
                    )
    else:
        logger.info("Generalization set is empty or incomplete. Skipping generalization evaluation.")

    logger.info("--- NHiTS Kaggle Training Script Finished ---")


if __name__ == "__main__":
    main()
