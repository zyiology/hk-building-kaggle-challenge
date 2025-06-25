import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from neuralforecast import NeuralForecast
from neuralforecast.models import NHITS
from sklearn.metrics import mean_absolute_error
from src.nhits.data_preprocessing import (
    main as preprocess_data,
    WEATHER_COLUMNS_TO_USE,  # Assuming this is a list of column names
)
import logging
from sklearn.model_selection import train_test_split
from pathlib import Path
import pickle
from src.nhits.evaluate_NHITS import evaluate_model_on_set, plot_forecasts_for_meter
from src.config import Config
# import pytorch_lightning

# --- Configuration ---
# File Paths
# Assuming the script is in project_root/src/nhits_module/train_script.py
# and ids_to_skip.csv is in project_root/src/nhits/ids_to_skip.csv
# and results are in project_root/results/figures


# --- Logging Setup ---

log_filepath = (
    Config.PROJECT_ROOT
    / "logs"
    / f"train_nhits_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
)
log_filepath.parent.mkdir(parents=True, exist_ok=True)  # Ensure log directory exists
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(log_filepath),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[
        logging.FileHandler(
            Config.PROJECT_ROOT
            / "logs"
            / f"train_nhits_{pd.Timestamp.now().strftime('%Y%m%d_%H%M%S')}.log"
        ),
        logging.StreamHandler(),
    ],
)

logger = logging.getLogger(__name__)

# --- Helper Functions ---


def load_ids_to_skip(file_path: Path) -> list[str]:
    """Loads unique IDs to skip from a CSV file."""
    if not file_path.exists():
        logger.warning(f"Skip IDs file not found at {file_path}. Returning empty list.")
        return []
    with open(file_path, "r") as f:
        ids = [
            line.strip('"\n,')
            for line in f
            if line.strip()  # skip blanks
        ]
    logger.info(f"Loaded {len(ids)} IDs to skip from {file_path}")
    return ids


def prepare_data_splits(
    raw_df: pd.DataFrame,
    ids_to_skip: list[str],
    horizon: int,
    input_size: int,
    generalization_ratio: float,
) -> (
    None
    | tuple[
        pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, list[str]
    ]
):
    """
    Prepares training, testing, and generalization data splits.
    Also creates the static features DataFrame.
    """
    logger.info("Preparing data splits...")

    # Ensure 'site_type' is present for static features
    if "site_type" not in raw_df.columns:
        raise ValueError(
            "'site_type' column is required in the raw DataFrame for static features."
        )

    site_type_list = list(raw_df["site_type"].unique())
    logger.info(f"Found site types: {site_type_list}")

    # Drop original 'site_id' and 'site_type' columns as they will be part of static_df
    # or are not needed in the main time series df for NeuralForecast processing
    data_df = raw_df.copy()
    if "site_id" in data_df.columns:
        data_df = data_df.drop(columns=["site_id"])
    # 'site_type' column will be dropped after extracting unique site types for static_df

    unique_ids_all = data_df["unique_id"].unique()
    logger.info(f"Total unique IDs initially: {len(unique_ids_all)}")

    unique_ids_filtered = [uid for uid in unique_ids_all if uid not in ids_to_skip]
    logger.info(f"Unique IDs after filtering skip list: {len(unique_ids_filtered)}")

    if not unique_ids_filtered:
        logger.error("No unique IDs left after filtering. Cannot proceed.")
        return None

    # Create static DataFrame for all relevant unique IDs
    static_df_rows = []
    for uid in unique_ids_filtered:
        # Assuming unique_id format is "someID_siteTypeValue_..."
        # Or, get site_type from the original raw_df for this uid
        site_type_for_uid = uid.split("_")[1]
        row = {"unique_id": uid}
        for st in site_type_list:
            row[st] = 1 if st == site_type_for_uid else 0
        static_df_rows.append(row)
    static_df_all = pd.DataFrame(static_df_rows)
    static_df_all.set_index(
        "unique_id", inplace=True
    )  # NeuralForecast prefers index for static_df

    # Drop 'site_type' from main data_df as it's now in static_df
    if "site_type" in data_df.columns:
        data_df = data_df.drop(columns=["site_type"])

    # Split unique_ids for main training/testing and generalization using sklearn
    main_ids, generalization_ids = train_test_split(
        unique_ids_filtered,
        test_size=generalization_ratio,
        random_state=42,
    )

    logger.info(
        f"Main set IDs: {len(main_ids)}, Generalization set IDs: {len(generalization_ids)}"
    )

    train_dfs, test_dfs = [], []
    gen_train_dfs, gen_test_dfs = [], []

    def process_ids_for_split(ids_list, target_train_list, target_test_list):
        for meter_id in ids_list:
            meter_df = data_df[data_df["unique_id"] == meter_id].sort_values("ds")
            if (
                len(meter_df) < horizon + input_size
            ):  # Min length for one train window and one test window
                logger.warning(
                    f"Skipping meter {meter_id}: not enough data points ({len(meter_df)}) "
                    f"for horizon {horizon} and input_size {input_size}"
                )
                continue

            test_df_meter = meter_df.tail(horizon)
            train_df_meter = meter_df.iloc[:-horizon]

            if len(train_df_meter) >= input_size:
                target_train_list.append(train_df_meter)
                target_test_list.append(test_df_meter)
            else:
                logger.warning(
                    f"Skipping meter {meter_id} for training: train part too short"
                    f" ({len(train_df_meter)}) for input_size {input_size}"
                )

    process_ids_for_split(main_ids, train_dfs, test_dfs)
    process_ids_for_split(generalization_ids, gen_train_dfs, gen_test_dfs)

    final_train_df = pd.concat(train_dfs) if train_dfs else pd.DataFrame()
    final_test_df = pd.concat(test_dfs) if test_dfs else pd.DataFrame()
    final_gen_train_df = pd.concat(gen_train_dfs) if gen_train_dfs else pd.DataFrame()
    final_gen_test_df = pd.concat(gen_test_dfs) if gen_test_dfs else pd.DataFrame()

    logger.info(
        f"Training set size: {len(final_train_df)} rows from "
        f"{len(final_train_df['unique_id'].unique()) if not final_train_df.empty else 0} series."
    )
    logger.info(
        f"Test set size: {len(final_test_df)} rows from "
        f"{len(final_test_df['unique_id'].unique()) if not final_test_df.empty else 0} series."
    )
    logger.info(
        f"Generalization Train set size: {len(final_gen_train_df)} rows from "
        f"{len(final_gen_train_df['unique_id'].unique()) if not final_gen_train_df.empty else 0} series."
    )
    logger.info(
        f"Generalization Test set size: {len(final_gen_test_df)} rows from "
        f"{len(final_gen_test_df['unique_id'].unique()) if not final_gen_test_df.empty else 0} series."
    )

    return (
        final_train_df,
        final_test_df,
        final_gen_train_df,
        final_gen_test_df,
        static_df_all,
        site_type_list,
    )


def train_nhits_model(
    train_df: pd.DataFrame,
    static_df: pd.DataFrame,
    site_type_list: list[str],  # Used as stat_exog_list
    weather_cols: list[str],  # Used as futr_exog_list
    model_config: dict,
    horizon: int,
    input_size: int,
    val_size_for_fit: int,
):
    """Initializes, trains, and returns the NHITS model."""
    logger.info("Initializing and training NHITS model...")

    model = NHITS(
        h=horizon,
        input_size=input_size,
        futr_exog_list=weather_cols,
        stat_exog_list=site_type_list,
        **model_config,  # Spread the rest of the config
    )

    nf = NeuralForecast(models=[model], freq="h")  # Assuming hourly frequency

    # Filter static_df to include only unique_ids present in train_df
    # NeuralForecast does this internally, but it's good practice.
    train_ids = train_df["unique_id"].unique()
    static_df_filtered_for_train = static_df[static_df.index.isin(train_ids)]

    nf.fit(
        df=train_df, static_df=static_df_filtered_for_train, val_size=val_size_for_fit
    )
    logger.info("Model training complete.")
    return nf


# --- Main Orchestration ---
def main():
    sns.set_style("whitegrid")

    # 1. Load initial data
    logger.info("Loading and preprocessing initial data...")
    raw_data_df = (
        preprocess_data()
    )  # Assumes this returns df with unique_id, ds, y, weather_cols, site_type, site_id

    if raw_data_df.empty:
        logger.error("Preprocessing returned an empty DataFrame. Exiting.")
        return

    ids_to_skip = load_ids_to_skip(Config.IDS_TO_SKIP_PATH)

    splits_save_path = Config.PROJECT_ROOT / "data" / "data_splits.pkl"

    if not splits_save_path.exists():
        # 2. Prepare data splits and static features
        data_splits = prepare_data_splits(
            raw_data_df,
            ids_to_skip,
            Config.HORIZON,
            Config.INPUT_SIZE,
            Config.GENERALIZATION_SET_RATIO,
        )

        # save data splits to pkl
        if data_splits is not None:
            with open(splits_save_path, "wb") as f:
                pickle.dump(data_splits, f)
            logger.info(f"Data splits saved to {splits_save_path}")
        else:
            raise ValueError(
                "Data splits preparation returned None. Cannot proceed with training."
            )
    else:
        with open(splits_save_path, "rb") as f:
            data_splits = pickle.load(f)

        if not isinstance(data_splits, tuple) or len(data_splits) != 6:
            raise ValueError(
                f"Loaded data splits from {splits_save_path} are not in the expected format."
            )

    train_df, test_df, gen_train_df, gen_test_df, static_df_all, site_type_list = (
        data_splits
    )

    if train_df is None or train_df.empty:
        logger.error("No training data available after splitting. Exiting.")
        return
    if test_df is None or test_df.empty:
        logger.error("No test data available after splitting. Exiting.")
        return
    if static_df_all is None or static_df_all.empty:
        logger.error("Static features DataFrame is empty. Exiting.")
        return
    if not site_type_list:
        logger.error("Site type list is empty. Exiting")
        return

    # 3. Train the model
    # val_size for nf.fit should be related to horizon
    nf_model = train_nhits_model(
        train_df,
        static_df_all,
        site_type_list,
        WEATHER_COLUMNS_TO_USE,
        Config.NHITS_MODEL_CONFIG,
        Config.HORIZON,
        Config.INPUT_SIZE,
        val_size_for_fit=Config.HORIZON,
    )

    # 4. Evaluate on the main test set
    eval_df_test, mae_test = evaluate_model_on_set(
        nf_model=nf_model,
        static_df=static_df_all,
        ground_truth_df=test_df,
        set_name="Test Set",
        history_df=train_df,
    )

    # 5. Save the trained model
    logger.info(f"Saving model to {Config.MODEL_SAVE_PATH}...")
    nf_model.save(
        str(Config.MODEL_SAVE_PATH), overwrite=True
    )  # Ensure path is string for older versions

    # save columns of static_df_all for future reference
    static_df_all.to_csv(Config.static_df_csv_path)

    # 6. Plot results for the main test set
    if not eval_df_test.empty:
        logger.info("Plotting results for the main test set...")
        for meter_id in eval_df_test["unique_id"].unique():
            history_meter_data = train_df[train_df["unique_id"] == meter_id]
            eval_meter_data = eval_df_test[eval_df_test["unique_id"] == meter_id]
            if not history_meter_data.empty and not eval_meter_data.empty:
                plot_forecasts_for_meter(
                    history_meter_data,
                    eval_meter_data,
                    meter_id,
                    Config.RESULTS_DIR,
                    "Forecast",
                )
            else:
                logger.warning(
                    f"Skipping plot for meter {meter_id} in test set due to missing history or eval data."
                )

    # 7. Evaluate on the generalization set
    if (
        gen_train_df is None
        or gen_test_df is None
        or gen_train_df.empty
        or gen_test_df.empty
    ):
        logger.info(
            "Generalization set is empty or incomplete. Skipping generalization evaluation."
        )
    else:
        logger.info("\n--- Testing generalization on new time series ---")
        eval_df_gen, mae_gen = evaluate_model_on_set(
            nf_model,
            static_df_all,
            gen_test_df,
            "Generalization Set",
            history_df=gen_train_df,
        )

        # 8. Plot results for the generalization set
        if not eval_df_gen.empty:
            logger.info("Plotting results for the generalization set...")
            for meter_id in eval_df_gen["unique_id"].unique():
                # For plotting history, use the corresponding part from gen_train_df
                # The actual history used for prediction was input_size, but for plotting context,
                # we show the gen_train_df part before the forecast horizon.
                history_meter_data = gen_train_df[gen_train_df["unique_id"] == meter_id]
                # history_meter_data already excludes the 'horizon' part which is in gen_test_df

                eval_meter_data = eval_df_gen[eval_df_gen["unique_id"] == meter_id]

                if not history_meter_data.empty and not eval_meter_data.empty:
                    plot_forecasts_for_meter(
                        history_meter_data,
                        eval_meter_data,
                        meter_id,
                        Config.RESULTS_DIR,
                        "Generalization Forecast",
                    )
                else:
                    logger.warning(
                        f"Skipping plot for meter {meter_id} in generalization set due to missing history or eval data."
                    )

    logger.info("--- Script execution finished ---")


if __name__ == "__main__":
    main()
