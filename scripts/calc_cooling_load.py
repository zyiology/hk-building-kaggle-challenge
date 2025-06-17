import os
import pandas as pd
from glob import glob

# from dataclasses import dataclass
from collections import defaultdict
from src.utils.formulae import cooling_load_formula

DATA_DIR = "data/zero_padded"
OUTPUT_DIR = "data/cooling_load_calculated"

os.makedirs(OUTPUT_DIR, exist_ok=True)

cooling_load_cols = {
    "CHWFWR": 0,
    "CHWRWT": 1,
    "CHWSWT": 2,
}


# @dataclass
# class CoolingLoadInput:
#     flow_rate: float | None = None
#     inflow_temp: float | None = None
#     outflow_temp: float | None = None

#     def is_complete(self) -> bool:
#         return (
#             self.flow_rate is not None
#             and self.inflow_temp is not None
#             and self.outflow_temp is not None
#         )


def create_list_len_3() -> list:
    return [None, None, None]


def process_csv(file_path):
    df = pd.read_csv(file_path, dtype=str)

    chiller_data: dict[str, list[str]] = defaultdict(create_list_len_3)

    # look for required columns
    for df_col in df.columns:
        for col_name, col_index in cooling_load_cols.items():
            if col_name in df_col:
                chiller_id = df_col.split(col_name)[0]
                chiller_data[chiller_id][col_index] = df_col

    for chiller_id, cols in chiller_data.items():
        if None in cols:
            print(f"Skipping {chiller_id} due to missing columns: {cols}")
            continue

        flow_rate_col, inflow_temp_col, outflow_temp_col = cols

        # Convert columns to numeric, errors='coerce' will turn non-numeric values into NaN
        df[flow_rate_col] = pd.to_numeric(df[flow_rate_col], errors="coerce")
        df[inflow_temp_col] = pd.to_numeric(df[inflow_temp_col], errors="coerce")
        df[outflow_temp_col] = pd.to_numeric(df[outflow_temp_col], errors="coerce")

        # apply the cooling load formula
        df[f"{chiller_id}cooling_load"] = cooling_load_formula(
            df[flow_rate_col],
            df[inflow_temp_col],
            df[outflow_temp_col],
        )

    # save the modified DataFrame to a new CSV file
    out_path = os.path.join(OUTPUT_DIR, os.path.basename(file_path))
    df.to_csv(out_path, index=False)


def main():
    csv_files = glob(os.path.join(DATA_DIR, "*.csv"))
    for csv_file in csv_files:
        process_csv(csv_file)


if __name__ == "__main__":
    main()
