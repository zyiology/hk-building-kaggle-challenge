import os
import pandas as pd
from glob import glob

DATA_DIR = "data/Buildings_Datasets"
OUTPUT_DIR = "data/zero_padded"
TIMESTAMP_COL = "record_timestamp"

os.makedirs(OUTPUT_DIR, exist_ok=True)


def zero_pad(ts: str) -> str:
    """
    Zero-pads all components of a datetime string.
    Handles formats like '1/1/2024 0:0' -> '01/01/2024 00:00'.
    Returns the zero-padded string in the same format as input.
    """
    if not isinstance(ts, str) or not ts.strip():
        return ts

    ts = ts.strip()
    # Split into date and time
    if " " in ts:
        date_part, time_part = ts.split(" ", 1)
    else:
        # No time part
        date_part, time_part = ts, ""

    # Zero-pad date part
    date_delim = "/" if "/" in date_part else "-"
    date_fields = date_part.split(date_delim)
    date_fields = [f"{int(f):02d}" for f in date_fields]

    # Zero-pad time part (if present)
    if time_part:
        time_fields = time_part.split(":")
        time_fields = [f"{int(f):02d}" for f in time_fields]
        padded = (
            f"{date_delim.join(date_fields)} {'{:s}'.format(':'.join(time_fields))}"
        )
    else:
        padded = date_delim.join(date_fields)

    return padded


def process_csv(file_path):
    df = pd.read_csv(file_path, dtype=str)
    if TIMESTAMP_COL in df.columns:
        df[TIMESTAMP_COL] = df[TIMESTAMP_COL].astype(str).apply(zero_pad)
        out_path = os.path.join(OUTPUT_DIR, os.path.basename(file_path))
        df.to_csv(out_path, index=False)
        print(f"Processed: {file_path} -> {out_path}")
    else:
        print(f"Skipped (no '{TIMESTAMP_COL}'): {file_path}")


def main():
    csv_files = glob(os.path.join(DATA_DIR, "*.csv"))
    for csv_file in csv_files:
        process_csv(csv_file)


if __name__ == "__main__":
    main()
