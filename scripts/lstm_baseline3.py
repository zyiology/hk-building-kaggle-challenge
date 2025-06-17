import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from src.data_processing_a import load_data
from pathlib import Path


# 1. Reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# 2. Dataset with multiple features (lag + calendar)
class TimeSeriesDataset(Dataset):
    def __init__(self, data_array, window_size, horizon):
        """
        data_array: NumPy array of shape (N, num_features)
          where feature 0 is scaled_load, and other columns are lags + calendar.
        window_size: how many past hours to stack
        horizon: how many future steps (typically 1 for recursive forecasting)
        """
        self.data = data_array.astype(np.float32)
        self.window_size = window_size
        self.horizon = horizon
        self.X, self.y = self.create_windows()

    def create_windows(self):
        X, y = [], []
        N, num_feat = self.data.shape
        for i in range(N - self.window_size - self.horizon + 1):
            X.append(
                self.data[i : i + self.window_size, :]
            )  # shape: (window_size, num_feat)
            # take only the scaled_load (feature 0) as the prediction target
            y.append(
                self.data[i + self.window_size : i + self.window_size + self.horizon, 0]
            )
        return np.array(X), np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# 3. LSTM: input_size = num_features, output_size = horizon (often =1)
class LSTMRegressor(nn.Module):
    def __init__(
        self, input_size, hidden_size=128, num_layers=2, dropout=0.1, output_size=1
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        # x: (batch_size, window_size, input_size)
        out, _ = self.lstm(x)  # out: (batch_size, window_size, hidden_size)
        last = out[
            :, -1, :
        ]  # take hidden state at final time step → (batch_size, hidden_size)
        return self.fc(last)  # (batch_size, output_size)


# 4. Data preparation (with scaling, calendar, and lags)
def prepare_data(file_path, window_size, horizon):
    df = load_data(file_path)
    df = df.resample("h").mean()
    df["total_cooling_load"] = df[[c for c in df.columns if "cooling_load" in c]].sum(
        axis=1
    )

    # 4a. Scale the main series
    scaler = StandardScaler()
    load_values = df["total_cooling_load"].values.reshape(-1, 1)
    df["scaled_load"] = scaler.fit_transform(load_values)

    # 4b. Create calendar features
    df["hour"] = df.index.hour
    df["dow"] = df.index.dayofweek
    df["month"] = df.index.month - 1

    df["sin_h"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["cos_h"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["sin_dow"] = np.sin(2 * np.pi * df["dow"] / 7)
    df["cos_dow"] = np.cos(2 * np.pi * df["dow"] / 7)
    df["sin_m"] = np.sin(2 * np.pi * df["month"] / 12)
    df["cos_m"] = np.cos(2 * np.pi * df["month"] / 12)

    # 4c. Create lag features (optional; only if you want them)
    df["lag_24h"] = df["scaled_load"].shift(24)
    df["lag_168h"] = df["scaled_load"].shift(168)
    # If you have >1 year: df["lag_8760h"] = df["scaled_load"].shift(8760)

    # 4d. Drop NaNs (the first 168 or 8760 rows)
    df = df.dropna()

    # 4e. Stack final feature array
    feature_cols = [
        "scaled_load",
        "sin_h",
        "cos_h",
        "sin_dow",
        "cos_dow",
        "sin_m",
        "cos_m",
        "lag_24h",
        "lag_168h",
        # +["lag_8760h"] if you included it
    ]
    data_array = df[feature_cols].values  # shape: (N, num_features)

    # 4f. Train/Test split (last 30 days as real test)
    last = df.index.max()
    start = last - pd.Timedelta(days=30)
    test_idx = df.index >= start
    train_data = data_array[~test_idx]
    test_data = data_array[test_idx]
    test_index = df.index[test_idx]

    return train_data, test_data, test_index, scaler


# 5. Training loop (one‐step ahead)
def train_lstm(
    train_data, window_size, horizon, device, epochs=50, batch_size=32, lr=1e-3
):
    dataset = TimeSeriesDataset(train_data, window_size, horizon)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True)

    input_size = train_data.shape[1]  # number of features
    model = LSTMRegressor(
        input_size=input_size,
        hidden_size=128,
        num_layers=2,
        dropout=0.1,
        output_size=horizon,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    for epoch in range(epochs):
        model.train()
        train_losses = []
        for X, y in loader:
            X = X.to(device)  # shape: (batch, window_size, num_features)
            y = y.to(device)  # shape: (batch, horizon)

            optimizer.zero_grad()
            out = model(X)  # shape: (batch, horizon)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        avg_train_loss = np.mean(train_losses)
        print(f"Epoch {epoch + 1}/{epochs} — Train Loss: {avg_train_loss:.6f}")

        # (Optional) if you have a validation split, compute val_loss here and track best_val_loss

    return model


# 6. Recursive forecast (for 30 days = 720 steps)
def forecast_lstm(model, last_window, horizon_steps, device, scaler):
    """
    last_window: NumPy array of shape (window_size, num_features),
      where the first column ("scaled_load") is the last true scaled value.
    horizon_steps: how many hours to forecast (e.g. 720).
    """
    model.eval()
    preds_scaled = []
    # Prepare initial input_seq: (1, window_size, num_features)
    input_seq = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0).to(device)

    with torch.no_grad():
        for _ in range(horizon_steps):
            out = model(input_seq)  # shape: (1, 1), the next scaled_load
            next_scaled = out[0, 0].item()
            preds_scaled.append(next_scaled)

            # Build next input step with calendar + lag features
            # We compute the next row’s calendar features from the timestamp
            # Equivalent code would require knowing the next timestamp. Simplest: shift input_seq by 1
            next_feat_vec = input_seq[:, -1, :].cpu().numpy().copy()
            # Overwrite feature‐0 with next_scaled:
            next_feat_vec[0, 0] = next_scaled

            # For calendar features, you’d recompute sin_h, cos_h, etc.
            # assuming you know the timestamp, but for now let’s just shift old features:
            #   shift everything left by 1
            seq_np = input_seq.cpu().numpy().squeeze(0)
            seq_np = np.vstack(
                [seq_np[1:], next_feat_vec]
            )  # shape (window_size, num_features)
            input_seq = (
                torch.tensor(seq_np, dtype=torch.float32).unsqueeze(0).to(device)
            )

    # Invert the scaling on preds_scaled
    scaled_array = np.array(preds_scaled).reshape(-1, 1)
    preds_raw = scaler.inverse_transform(scaled_array).flatten()
    return preds_raw


# 7. Putting it in main()
def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    file_path = "data/cooling_load_calculated/Building_A_summary_table.csv"
    window_size = 168  # 7 days of past data
    horizon = 1  # train one‐step ahead

    print("Preparing data...")
    train_data, test_data, test_index, scaler = prepare_data(
        file_path, window_size, horizon
    )

    # Split off the final 10% of train_data as validation (optional but recommended)
    split_idx = int(len(train_data) * 0.9)
    train_split = train_data[:split_idx]
    val_split = train_data[split_idx:]

    print("Training LSTM (one-step ahead)...")
    model = train_lstm(
        train_split,
        window_size,
        horizon=1,
        device=device,
        epochs=23,
        batch_size=32,
        lr=1e-3,
    )

    # Forecast 720 hours recursively
    print("Forecasting next 30 days (720 hours)...")
    last_window = train_data[-window_size:]  # shape: (168, num_features)
    preds_raw = forecast_lstm(
        model, last_window, horizon_steps=720, device=device, scaler=scaler
    )

    # Compare against test_data’s first column (scaled_load)
    y_true_raw = scaler.inverse_transform(
        test_data[:720, 0].reshape(-1, 1)
    ).flatten()  # first 720 ground‐truths
    y_pred_raw = preds_raw[:720]

    rmse = np.sqrt(mean_squared_error(y_true_raw, y_pred_raw))
    nrmse = rmse / (y_true_raw.max() - y_true_raw.min())
    print(f"LSTM NRMSE: {nrmse:.4f}")

    # Save to CSV
    eval_df = pd.DataFrame(
        {
            "record_timestamp": test_index[:720],
            "actual": y_true_raw,
            "predicted": y_pred_raw,
        }
    )
    output_dir = Path("results")
    output_dir.mkdir(exist_ok=True, parents=True)
    eval_df.to_csv(output_dir / "lstm_predictions.csv", index=False)


if __name__ == "__main__":
    main()
