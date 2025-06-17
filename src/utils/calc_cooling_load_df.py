import pandas as pd
from collections import defaultdict
from src.utils.formulae import cooling_load_formula

cooling_load_cols = {
    "CHWFWR": 0,
    "CHWRWT": 1,
    "CHWSWT": 2,
}


def create_list_len_3() -> list:
    """Creates a list of length 3 initialized with None."""
    return [None, None, None]


def process_df(df: pd.DataFrame) -> pd.DataFrame:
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

    # add up all cooling loads
    to_add_cols = [
        col
        for col in df.columns
        if "cooling_load" in col and "total_cooling_load" not in col
    ]
    if to_add_cols:
        df["total_cooling_load"] = df[to_add_cols].sum(axis=1)
    else:
        df["total_cooling_load"] = -9999999
    return df
