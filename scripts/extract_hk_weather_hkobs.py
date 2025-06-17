from pathlib import Path

if __name__ == "__main__":
    folder_path = Path("data/hk_weather")

    # find all .csv files in the folder
    csv_files = list(folder_path.glob("*.csv"))

    print(f"Found csv files: {csv_files}")
