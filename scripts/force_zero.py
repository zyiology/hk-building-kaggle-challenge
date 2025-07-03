#!/usr/bin/env python3
"""
Scale CSV Utility Script

This script scales the 'predicted_load' column in a CSV file based on building_id matching.
It applies different scaling factors to rows where building_id contains specific search terms.

Author: Data Science Team
Date: 2025-06-18
"""

import pandas as pd
import argparse
import logging
from pathlib import Path
from typing import Dict, Union
import sys


def setup_logging(verbose: bool = False) -> None:
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.StreamHandler(sys.stdout)],
    )


def zero_weekends(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    target_building_id_list: list[str],
    building_id_col: str = "building_id",
    predicted_load_col: str = "predicted_load",
    timestamp_col: str = "prediction_time",
) -> None:
    """
    Set weekends for specific buildings to zero in the predicted_load column.

    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
        target_building_id_list: List of building identifiers to zero weekends for
        building_id_col: Name of the building ID column (default: 'building_id')
        predicted_load_col: Name of the predicted load column (default: 'predicted_load')
    """
    logger = logging.getLogger(__name__)

    # Read the CSV file
    logger.info(f"Reading CSV file: {input_file}")
    try:
        df = pd.read_csv(input_file)
        logger.info(f"Successfully loaded {len(df)} rows")
    except Exception as e:
        logger.error(f"Error reading CSV file: {e}")
        raise

    # Validate required columns exist
    if building_id_col not in df.columns:
        raise ValueError(
            f"Column '{building_id_col}' not found in CSV. Available columns: {list(df.columns)}"
        )

    if predicted_load_col not in df.columns:
        raise ValueError(
            f"Column '{predicted_load_col}' not found in CSV. Available columns: {list(df.columns)}"
        )

    if timestamp_col not in df.columns:
        raise ValueError(
            f"Column '{timestamp_col}' not found in CSV. Available columns: {list(df.columns)}"
        )

    # Create a copy to avoid modifying original data
    df_zeroed = df.copy()

    df_zeroed[timestamp_col] = pd.to_datetime(df_zeroed[timestamp_col], errors="coerce")

    for building_id in target_building_id_list:
        # find rows that match the building_id and are on weekends OR between 1800-0600
        mask = df_zeroed[building_id_col].str.contains(
            building_id, case=False, na=False
        ) & (
            (df_zeroed[timestamp_col].dt.dayofweek >= 5)  # 5 = Saturday, 6 = Sunday
            | (df_zeroed[timestamp_col].dt.hour >= 18)
            | (df_zeroed[timestamp_col].dt.hour <= 6)
        )

        matched_rows = df_zeroed[mask]
        if matched_rows.empty:
            logger.warning(
                f"No rows found for building '{building_id}' on weekends. Skipping..."
            )
            continue

        # Zero out the predicted_load for these rows
        df_zeroed.loc[mask, predicted_load_col] = 0.0
        logger.info(
            f"Zeroed {len(matched_rows)} rows for building '{building_id}' on weekends."
        )

    # Save the zeroed data
    logger.info(f"Saving zeroed data to: {output_file}")
    try:
        df_zeroed.to_csv(output_file, index=False)
        logger.info(f"Successfully saved {len(df_zeroed)} rows")
    except Exception as e:
        logger.error(f"Error saving CSV file: {e}")
        raise


def parse_building_id_list(scaling_str: str) -> list[str]:
    """
    Parse scaling map from command line string format.

    Args:
        scaling_str: String in format "BuildingA,BuildingB"

    Returns:
        Dictionary mapping building identifiers to scaling factors
    """
    if not scaling_str:
        raise ValueError("Scaling string cannot be empty")

    # Split by comma and strip whitespace
    building_ids = [id.strip() for id in scaling_str.split(",") if id.strip()]
    if not building_ids:
        raise ValueError("No valid building IDs found in the input string")

    return building_ids


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description="Scale predicted_load column in CSV based on building_id matching",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m scripts.force_zero results/ensemble/20250703_170829_submission.csv "BuildingA"
        """,
    )

    parser.add_argument("input_file", type=str, help="Path to input CSV file")

    parser.add_argument(
        "target_building_id_list",
        type=str,
        help='List in format "BuildingA,BuildingB"',
    )

    parser.add_argument(
        "--output_file",
        type=str,
        help="Path to output CSV file",
        required=False,
        default=None,
    )

    parser.add_argument(
        "--building-id-col",
        type=str,
        default="building_id",
        help="Name of the building ID column (default: building_id)",
        required=False,
    )

    parser.add_argument(
        "--predicted-load-col",
        type=str,
        default="predicted_load",
        help="Name of the predicted load column (default: predicted_load)",
        required=False,
    )

    parser.add_argument(
        "--timestamp-col",
        type=str,
        default="prediction_time",
        help="Name of the timestamp column (default: prediction_time)",
        required=False,
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    try:
        # Parse scaling map
        target_building_id_list = parse_building_id_list(args.target_building_id_list)
        logger.info(f"Parsed scaling map: {target_building_id_list}")

        # Validate input file exists
        input_path = Path(args.input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {args.input_file}")

        if args.output_file is None:
            # If no output file is specified, use input file with "_zeroed" suffix
            output_path = input_path.with_name(
                f"{input_path.stem}_zeroed{input_path.suffix}"
            )
        else:
            output_path = Path(args.output_file)

        # Apply scaling
        zero_weekends(
            input_file=input_path,
            output_file=output_path,
            target_building_id_list=target_building_id_list,
            building_id_col=args.building_id_col,
            predicted_load_col=args.predicted_load_col,
            timestamp_col=args.timestamp_col,
        )

        logger.info("Scaling completed successfully!")

    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
