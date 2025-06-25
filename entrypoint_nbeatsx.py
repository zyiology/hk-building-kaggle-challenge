import argparse
import logging
import os
import sys

# Ensure src directory is in Python path if running from project root
# This helps in locating src.nbeatsx.train_pooled
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from src.nbeatsx.train_pooled import main as main_nbeatsx
from src.nbeatsx.train_pooled import (
    MODEL_DIR as NBEATSX_MODEL_DIR,
)  # Get MODEL_DIR for logging


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Run N-BEATSx pooled training and prediction workflow."
    )

    # Data related arguments copied from nbeatsx/train_pooled.py for consistency
    parser.add_argument(
        "--freq",
        type=str,
        default="h",
        help="Frequency of the time series data (e.g., 'h', 'D').",
    )

    # NBEATSx model arguments
    parser.add_argument("--h", type=int, default=41 * 24, help="Forecast horizon.")
    parser.add_argument(
        "--input_size",
        type=int,
        default=2 * 41 * 24,  # Defaulting to 2 * horizon
        help="Lookback window size (autoregressive input).",
    )
    parser.add_argument(
        "--n_blocks",
        type=str,
        default="[1,1,1]",
        help="List of integers for number of blocks per stack. Pass as a string e.g., '[1,1,1]'.",
    )
    parser.add_argument(
        "--mlp_units",
        type=str,
        default="[[256,256],[256,256],[256,256]]",
        help="List of lists for MLP units per stack. Pass as a string e.g., '[[256,256],[256,256]]'.",
    )
    parser.add_argument(
        "--stack_types",
        type=str,
        default="['identity','trend','seasonality']",
        help="List of stack types. Pass as a string e.g., ['identity','trend','seasonality']",
    )
    parser.add_argument(
        "--loss",
        type=str,
        default="MAE",
        help="Loss function from NeuralForecast.losses.pytorch (e.g., MAE, MQLoss).",
    )

    # Training arguments
    parser.add_argument(
        "--max_steps",
        type=int,
        default=1000,  # XGBoost used 1000 for base, 200 for FT. NBEATSx might need more/less.
        help="Maximum training steps for base model.",
    )
    # parser.add_argument(
    #     "--max_steps_ft",
    #     type=int,
    #     default=200, # Example, can be tuned
    #     help="Maximum training steps for fine-tuning."
    # ) # Note: train_pooled.py currently uses same max_steps for base and FT. This could be enhanced.

    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-3,
        help="Learning rate for base model.",
    )
    # parser.add_argument(
    #     "--learning_rate_ft",
    #     type=float,
    #     default=1e-4,
    #     help="Learning rate for fine-tuning. Often smaller."
    # ) # Note: train_pooled.py currently uses same LR. This could be enhanced.

    parser.add_argument(
        "--val_check_steps",
        type=int,
        default=50,
        help="Steps between validation checks.",
    )
    parser.add_argument(
        "--early_stop_patience_steps",
        type=int,
        default=5,  # More aggressive than XGBoost's 50/20
        help="Patience for early stopping. -1 to disable.",
    )
    parser.add_argument(
        "--random_seed", type=int, default=42, help="Random seed for reproducibility."
    )
    parser.add_argument(
        "--val_size",
        type=int,
        default=0,  # Default in train_pooled.py uses h if 0
        help="Validation size for nf.fit during base training (e.g., number of steps from end of each series). If 0, uses horizon h.",
    )
    parser.add_argument(
        "--val_size_ft",
        type=int,
        default=0,  # Default in train_pooled.py uses h if 0
        help="Validation size for nf.fit during fine-tuning. If 0, uses horizon h.",
    )

    # General arguments
    parser.add_argument(
        "--skip_processing",
        action="store_true",  # Changed to action='store_true' for boolean flag
        help="If set, directly produce submission file from previous predictions (not implemented for NBEATSx yet).",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    # Ensure the model directory exists for logging
    os.makedirs(NBEATSX_MODEL_DIR, exist_ok=True)
    log_file_name = "nbeatsx_entrypoint.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(os.path.join(NBEATSX_MODEL_DIR, log_file_name)),
            logging.StreamHandler(),
        ],
        force=True,  # Override any existing logger configurations
    )
    logger = logging.getLogger(__name__)
    logger.info(f"Entrypoint arguments: {args}")

    if args.skip_processing:
        logger.warning(
            "--skip_processing is not fully implemented for NBEATSx entrypoint yet. Attempting to run main workflow."
        )
        # Potentially, one could add logic here to call only the submission part if predictions exist.
        # For now, it will run the full main_nbeatsx or one could raise NotImplementedError.

    # Convert string list/list-of-lists arguments from string to Python objects
    # This is done here so that main_nbeatsx receives them in correct type
    try:
        args.n_blocks = eval(args.n_blocks)
        args.mlp_units = eval(args.mlp_units)
        args.stack_types = eval(args.stack_types)
    except Exception as e:
        logger.error(
            f"Error parsing model architecture arguments (n_blocks, mlp_units, stack_types): {e}"
        )
        logger.error(
            "Please ensure they are Python-compatible list strings, e.g., [1,1,1] or [['relu'],['relu']]"
        )
        sys.exit(1)

    # Dynamically import loss class from neuralforecast.losses.pytorch
    # This is to avoid direct import of specific losses if user wants to specify a different one
    # and to ensure the loss class is available.
    loss_module_name = "neuralforecast.losses.pytorch"
    try:
        loss_module = __import__(loss_module_name, fromlist=[args.loss])
        selected_loss_class = getattr(loss_module, args.loss)
        # args.loss will now hold the class itself, if train_pooled.py expects that.
        # Or, train_pooled.py can do this eval itself.
        # The current train_pooled.py uses eval(args.loss)(), so it expects string.
        # Keeping args.loss as string for compatibility with train_pooled.py's eval.
        logger.info(f"Successfully checked availability of loss function: {args.loss}")

    except ImportError:
        logger.error(
            f"Could not import module {loss_module_name}. Ensure NeuralForecast is installed."
        )
        sys.exit(1)
    except AttributeError:
        logger.error(f"Loss function '{args.loss}' not found in {loss_module_name}.")
        sys.exit(1)
    except Exception as e:
        logger.error(
            f"An error occurred while trying to load loss function '{args.loss}': {e}"
        )
        sys.exit(1)

    # Call the main function in train_pooled.py
    # Note: main_nbeatsx is not actually run in the agent's environment.
    # This script sets up the structure.
    main_nbeatsx(args)
    logger.info(
        "Entrypoint script for N-BEATSx is defined. To run, uncomment main_nbeatsx(args) call."
    )
    logger.info("Example local run: python entrypoint_nbeatsx.py --max_steps 10")
