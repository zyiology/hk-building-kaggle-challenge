import os
import zipfile
import pandas as pd
import argparse


def consolidate_csv_from_zips(folder_path: str, output_file: str):
    """
    Extract all CSV files from ZIP archives in a folder, concatenate into one DataFrame,
    and write out to a single CSV file.
    """
    data_frames = []
    columns = None

    # List all .zip files in the folder
    zip_files = [f for f in os.listdir(folder_path) if f.lower().endswith(".zip")]
    if not zip_files:
        print(f"No ZIP files found in {folder_path}")
        return

    for zip_name in zip_files:
        zip_path = os.path.join(folder_path, zip_name)
        with zipfile.ZipFile(zip_path, "r") as z:
            # Iterate through each CSV in the archive
            for member in z.namelist():
                if member.lower().endswith(".csv"):
                    print(f"Extracting {member} from {zip_name}")
                    with z.open(member) as csvfile:
                        # Read header once, then skip header rows in subsequent files
                        if columns is None:
                            df = pd.read_csv(csvfile)
                            columns = df.columns.tolist()
                        else:
                            df = pd.read_csv(
                                csvfile, header=None, names=columns, skiprows=1
                            )
                        data_frames.append(df)

    if data_frames:
        combined = pd.concat(data_frames, ignore_index=True)
        combined.to_csv(output_file, index=False)
        print(f"Consolidated CSV saved to: {output_file}")
    else:
        print(f"No CSV files extracted from ZIPs in {folder_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Consolidate CSV data from ZIP archives in each sub-folder of hk_weather"
    )
    parser.add_argument(
        "--hk_weather_dir",
        default=os.path.join(os.getcwd(), "data", "hk_weather"),
        help="Path to the data/hk_weather directory",
    )
    parser.add_argument(
        "--selected_sub_folders",
        nargs="*",
        default=None,
        help="List of specific sub-folders to process (e.g., air_temp, humidity, etc.). If not provided, all sub-folders will be processed.",
    )
    parser.add_argument(
        "--header_line",
        default=0,
        type=int,
        help="Line number to use as header in the CSV files (default: 0, which means the first line is the header).",
    )
    args = parser.parse_args()

    base_dir = args.hk_weather_dir
    # Iterate over each sub-folder (air_temp, humidity, ...)
    for sub in os.listdir(base_dir):
        if args.selected_sub_folders and sub not in args.selected_sub_folders:
            continue

        sub_path = os.path.join(base_dir, sub)
        if os.path.isdir(sub_path):
            output_csv = os.path.join(base_dir, f"{sub}_consolidated.csv")
            if os.path.exists(output_csv):
                print(f"Output file {output_csv} already exists. Skipping...")
                continue

            print(f"Processing folder: {sub_path}")
            try:
                consolidate_csv_from_zips(sub_path, output_csv)
            except Exception as e:
                print(f"Error processing {sub_path}: {e}")
                continue


if __name__ == "__main__":
    main()
