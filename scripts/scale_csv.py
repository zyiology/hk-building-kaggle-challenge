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


def scale_csv_by_building_id(
    input_file: Union[str, Path],
    output_file: Union[str, Path],
    building_scaling_map: Dict[str, float],
    building_id_col: str = "building_id",
    predicted_load_col: str = "predicted_load",
) -> None:
    """
    Scale predicted_load column based on building_id matching.

    Args:
        input_file: Path to input CSV file
        output_file: Path to output CSV file
        building_scaling_map: Dictionary mapping building identifiers to scaling factors
        building_id_col: Name of the building ID column (default: 'building_id')
        predicted_load_col: Name of the predicted load column (default: 'predicted_load')

    Example:
        building_scaling_map = {'A': 1.2, 'B': 0.8, 'C': 1.1}
        This will scale rows containing 'A' by 1.2, 'B' by 0.8, 'C' by 1.1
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

    # Create a copy to avoid modifying original data
    df_scaled = df.copy()

    # Track scaling statistics
    scaling_stats = {}

    # Apply scaling based on building_id matching
    for building_identifier, scale_factor in building_scaling_map.items():
        # Find rows where building_id contains the identifier
        mask = df_scaled[building_id_col].str.contains(
            building_identifier, case=False, na=False
        )
        matched_rows = mask.sum()

        if matched_rows > 0:
            logger.info(
                f"Scaling {matched_rows} rows containing '{building_identifier}' by factor {scale_factor}"
            )

            # Store original values for statistics
            original_values = df_scaled.loc[mask, predicted_load_col].copy()

            # Apply scaling
            df_scaled.loc[mask, predicted_load_col] *= scale_factor

            # Calculate statistics
            scaling_stats[building_identifier] = {
                "rows_affected": matched_rows,
                "scale_factor": scale_factor,
                "original_mean": original_values.mean(),
                "scaled_mean": df_scaled.loc[mask, predicted_load_col].mean(),
                "original_sum": original_values.sum(),
                "scaled_sum": df_scaled.loc[mask, predicted_load_col].sum(),
            }
        else:
            logger.warning(
                f"No rows found containing '{building_identifier}' in {building_id_col}"
            )

    # Save the scaled data
    logger.info(f"Saving scaled data to: {output_file}")
    try:
        df_scaled.to_csv(output_file, index=False)
        logger.info(f"Successfully saved {len(df_scaled)} rows")
    except Exception as e:
        logger.error(f"Error saving CSV file: {e}")
        raise

    # Print scaling summary
    logger.info("\n" + "=" * 50)
    logger.info("SCALING SUMMARY")
    logger.info("=" * 50)

    for building_id, stats in scaling_stats.items():
        logger.info(f"\nBuilding Identifier: {building_id}")
        logger.info(f"  Rows Affected: {stats['rows_affected']}")
        logger.info(f"  Scale Factor: {stats['scale_factor']}")
        logger.info(f"  Original Mean: {stats['original_mean']:.2f}")
        logger.info(f"  Scaled Mean: {stats['scaled_mean']:.2f}")
        logger.info(f"  Original Sum: {stats['original_sum']:.2f}")
        logger.info(f"  Scaled Sum: {stats['scaled_sum']:.2f}")

    total_rows_affected = sum(
        stats["rows_affected"] for stats in scaling_stats.values()
    )
    logger.info(f"\nTotal rows affected: {total_rows_affected}/{len(df)}")


def parse_scaling_map(scaling_str: str) -> Dict[str, float]:
    """
    Parse scaling map from command line string format.

    Args:
        scaling_str: String in format "A:1.2,B:0.8,C:1.1"

    Returns:
        Dictionary mapping building identifiers to scaling factors
    """
    scaling_map = {}

    try:
        pairs = scaling_str.split(",")
        for pair in pairs:
            building_id, scale_factor = pair.strip().split(":")
            scaling_map[building_id.strip()] = float(scale_factor.strip())
    except Exception as e:
        raise ValueError(
            f"Invalid scaling format. Expected 'A:1.2,B:0.8'. Got: {scaling_str}. Error: {e}"
        )

    return scaling_map


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(
        description="Scale predicted_load column in CSV based on building_id matching",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scale_csv.py input.csv output.csv "A:1.2,B:0.8,C:1.1,D:0.9"
  python scale_csv.py data/test.csv data/test_scaled.csv "A:1.1,B:0.95" --verbose
  python scale_csv.py predictions.csv scaled_predictions.csv "BuildingA:1.05,BuildingB:1.15"
  python -m scripts.scale_csv results/ensemble/20250704_123107_submission_zeroed.csv results/ensemble/20250704_123107_submission_zeroed_A040_B135_C095.csv "BuildingA:0.4,BuildingB:1.35,BuildingC:0.95"
  python -m scripts.scale_csv results/test_xgboost23_zeroed.csv results/test_xgboost23_zeroed_A200_C180.csv "BuildingA:2.0,BuildingC:1.8"
  
        """,
    )

    parser.add_argument("input_file", type=str, help="Path to input CSV file")

    parser.add_argument("output_file", type=str, help="Path to output CSV file")

    parser.add_argument(
        "scaling_map",
        type=str,
        help='Scaling map in format "A:1.2,B:0.8,C:1.1" where keys are building identifiers and values are scaling factors',
    )

    parser.add_argument(
        "--building-id-col",
        type=str,
        default="building_id",
        help="Name of the building ID column (default: building_id)",
    )

    parser.add_argument(
        "--predicted-load-col",
        type=str,
        default="predicted_load",
        help="Name of the predicted load column (default: predicted_load)",
    )

    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")

    args = parser.parse_args()

    # Setup logging
    setup_logging(args.verbose)
    logger = logging.getLogger(__name__)

    try:
        # Parse scaling map
        scaling_map = parse_scaling_map(args.scaling_map)
        logger.info(f"Parsed scaling map: {scaling_map}")

        # Validate input file exists
        input_path = Path(args.input_file)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {args.input_file}")

        # Create output directory if it doesn't exist
        output_path = Path(args.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Apply scaling
        scale_csv_by_building_id(
            input_file=args.input_file,
            output_file=args.output_file,
            building_scaling_map=scaling_map,
            building_id_col=args.building_id_col,
            predicted_load_col=args.predicted_load_col,
        )

        logger.info("Scaling completed successfully!")

    except Exception as e:
        logger.error(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
