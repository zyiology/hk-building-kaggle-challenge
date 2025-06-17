import pandas as pd
# from statsmodels.tsa.stattools import adfuller # For stationarity
# from sklearn.preprocessing import MinMaxScaler, StandardScaler # For scaling


def create_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Creates derived features like temperature differentials."""
    print("Creating derived features...")
    # Example: Temperature differential if relevant columns exist
    # This is highly dependent on the actual column names selected
    # Assuming columns like 'CHWSWT_System1' and 'CHWRWT_System1' exist
    # You'll need to generalize this based on actual selected columns
    for col in df.columns:
        if "CHWSWT" in col:
            system_id = col.replace("CHWSWT", "")  # Attempt to find a corresponding RWT
            rwt_col = f"CHWRWT{system_id}"
            if rwt_col in df.columns:
                df[f"TempDiff{system_id}"] = df[rwt_col] - df[col]
                print(f"  Created TempDiff{system_id}")

    # Add other time-based features if useful
    # df['hour_of_day'] = df.index.hour
    # df['day_of_week'] = df.index.dayofweek

    print("Derived feature creation complete.")
    return df


def check_and_apply_stationarity(df: pd.DataFrame, significance_level=0.05):
    """
    Tests for stationarity using ADF test and applies differencing if needed.
    Returns the (potentially) differenced DataFrame and a record of differencing.
    """
    print("Checking and applying stationarity (placeholder)...")
    # Placeholder: Implement ADF test and differencing for each series
    # differenced_df = df.copy()
    # for col in df.columns:
    #     result = adfuller(differenced_df[col].dropna())
    #     if result[1] > significance_level: # p-value > 0.05
    #         print(f"  {col} is non-stationary. Applying first difference.")
    #         differenced_df[col] = differenced_df[col].diff().dropna()
    #     else:
    #         print(f"  {col} is stationary.")
    # return differenced_df.dropna() # Drop NaNs from initial differencing
    return df  # Return original for now


def scale_features(df: pd.DataFrame, method="minmax"):
    """
    Scales features using MinMaxScaler or StandardScaler.
    Returns scaled DataFrame and the scaler objects.
    """
    print(f"Scaling features using {method} (placeholder)...")
    # Placeholder: Implement feature scaling
    # scalers = {}
    # scaled_df = df.copy()
    # for col in df.columns:
    #     if method == "minmax":
    #         scaler = MinMaxScaler()
    #     elif method == "standard":
    #         scaler = StandardScaler()
    #     else:
    #         raise ValueError("Unsupported scaling method")
    #     scaled_df[col] = scaler.fit_transform(df[[col]])
    #     scalers[col] = scaler
    # return scaled_df, scalers
    return df, {}  # Return original for now


# def create_sequences(data: pd.DataFrame, n_steps_in: int, n_steps_out: int):
#     """Prepares data for LSTM/GRU models by creating input/output sequences."""
#     print(f"Creating sequences with n_steps_in={n_steps_in}, n_steps_out={n_steps_out} (placeholder)...")
#     # Placeholder: Implement sequence creation
#     # X, y = list(), list()
#     # for i in range(len(data)):
#     #     end_ix = i + n_steps_in
#     #     out_end_ix = end_ix + n_steps_out
#     #     if out_end_ix > len(data):
#     #         break
#     #     seq_x, seq_y = data.iloc[i:end_ix, :], data.iloc[end_ix:out_end_ix, :] # Adjust y for target variables
#     #     X.append(seq_x)
#     #     y.append(seq_y)
#     # return np.array(X), np.array(y)
#     return data, data # Return original for now
