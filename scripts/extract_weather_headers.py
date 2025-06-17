import zipfile
import pandas as pd
from pathlib import Path
import json
from collections import defaultdict
import logging

# Set up logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def extract_csv_headers_from_zip(zip_path):
    """
    Extract headers from all CSV files within a zip archive.

    Args:
        zip_path (str): Path to the zip file

    Returns:
        dict: Dictionary with CSV filenames as keys and headers as values
    """
    headers_info = {}

    try:
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            # Get list of CSV files in the zip
            csv_files = [f for f in zip_ref.namelist() if f.endswith(".csv")]

            for csv_file in csv_files:
                try:
                    # Read just the first row to get headers
                    with zip_ref.open(csv_file) as file:
                        df = pd.read_csv(file, nrows=0)  # Read only headers
                        headers_info[csv_file] = list(df.columns)
                        logger.debug(
                            f"Extracted headers from {csv_file}: {list(df.columns)}"
                        )

                except Exception as e:
                    logger.warning(
                        f"Could not read headers from {csv_file} in {zip_path}: {e}"
                    )
                    headers_info[csv_file] = f"Error: {str(e)}"

    except Exception as e:
        logger.error(f"Could not process zip file {zip_path}: {e}")

    return headers_info


def scan_weather_data_headers(base_path="data/hk_weather"):
    """
    Scan all zip files in the weather data directory and extract CSV headers.

    Args:
        base_path (str): Base path to the weather data directory

    Returns:
        dict: Nested dictionary with folder -> zip_file -> csv_file -> headers structure
    """
    base_path = Path(base_path)
    all_headers = {}
    unique_headers = set()
    header_frequency = defaultdict(int)

    if not base_path.exists():
        logger.error(f"Base path {base_path} does not exist!")
        return None

    # Walk through all subdirectories
    for subfolder in base_path.iterdir():
        if subfolder.is_dir():
            logger.info(f"Processing subfolder: {subfolder.name}")
            all_headers[subfolder.name] = {}

            # Find all zip files in the subfolder
            zip_files = list(subfolder.glob("*.zip"))

            if not zip_files:
                logger.warning(f"No zip files found in {subfolder}")
                continue

            for zip_file in zip_files:
                logger.info(f"Processing zip file: {zip_file.name}")

                # Extract headers from this zip file
                headers_info = extract_csv_headers_from_zip(zip_file)
                all_headers[subfolder.name][zip_file.name] = headers_info

                # Collect unique headers for analysis
                for csv_file, headers in headers_info.items():
                    if isinstance(headers, list):
                        for header in headers:
                            unique_headers.add(header)
                            header_frequency[header] += 1

    return {
        "detailed_headers": all_headers,
        "unique_headers": sorted(list(unique_headers)),
        "header_frequency": dict(header_frequency),
    }


def save_header_analysis(header_data, output_path="data/weather_headers_analysis.json"):
    """
    Save the header analysis to a JSON file.

    Args:
        header_data (dict): Header analysis data
        output_path (str): Path to save the analysis
    """
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(header_data, f, indent=2, ensure_ascii=False)
        logger.info(f"Header analysis saved to {output_path}")
    except Exception as e:
        logger.error(f"Could not save header analysis: {e}")


def print_header_summary(header_data):
    """
    Print a summary of the header analysis.

    Args:
        header_data (dict): Header analysis data
    """
    if not header_data:
        print("No header data to summarize.")
        return

    print("\n" + "=" * 60)
    print("WEATHER DATA HEADER ANALYSIS SUMMARY")
    print("=" * 60)

    # Summary statistics
    total_subfolders = len(header_data["detailed_headers"])
    total_unique_headers = len(header_data["unique_headers"])

    print(f"Total subfolders processed: {total_subfolders}")
    print(f"Total unique headers found: {total_unique_headers}")

    # Show structure
    print("\nSubfolders found:")
    for subfolder, zip_data in header_data["detailed_headers"].items():
        zip_count = len(zip_data)
        csv_count = sum(len(csv_data) for csv_data in zip_data.values())
        print(f"  - {subfolder}: {zip_count} zip files, ~{csv_count} CSV files")

    # Most common headers
    print("\nMost common headers:")
    sorted_headers = sorted(
        header_data["header_frequency"].items(), key=lambda x: x[1], reverse=True
    )

    for header, count in sorted_headers[:15]:  # Show top 15
        print(f"  - {header}: appears {count} times")

    # All unique headers
    print(f"\nAll unique headers ({len(header_data['unique_headers'])}):")
    for i, header in enumerate(header_data["unique_headers"], 1):
        print(f"  {i:2d}. {header}")


def main():
    """Main function to run the header extraction analysis."""
    print("Starting weather data header extraction...")

    # Extract headers
    header_data = scan_weather_data_headers()

    if header_data:
        # Save analysis
        save_header_analysis(header_data)

        # Print summary
        print_header_summary(header_data)

        print("\nComplete analysis saved to: data/weather_headers_analysis.json")
    else:
        print("No data could be processed. Please check the data directory structure.")


if __name__ == "__main__":
    main()
