import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_squared_error
from src.data_processing_a import load_data
from pathlib import Path


# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TimeSeriesDataset(Dataset):
    def __init__(self, series, window_size, horizon):
        self.series = series.astype(np.float32)
        self.window_size = window_size
        self.horizon = horizon
        self.X, self.y = self.create_windows()

    def create_windows(self):
        X, y = [], []
        for i in range(len(self.series) - self.window_size - self.horizon + 1):
            X.append(self.series[i : i + self.window_size])
            y.append(
                self.series[i + self.window_size : i + self.window_size + self.horizon]
            )
        return np.array(X), np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class LSTMRegressor(nn.Module):
    def __init__(
        self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2, output_size=1
    ):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers, batch_first=True, dropout=dropout
        )
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out


def prepare_data(file_path, window_size, horizon):
    df = load_data(file_path)
    df = df.resample("h").mean()
    cooling_cols = [c for c in df.columns if "cooling_load" in c]
    df["total_cooling_load"] = df[cooling_cols].sum(axis=1)
    series = df["total_cooling_load"].values
    # Split into train/test
    last = df.index.max()
    start = last - pd.Timedelta(days=30)
    test_idx = df.index >= start
    train_series = series[~test_idx]
    test_series = series[test_idx]
    return train_series, test_series, df.index[test_idx]


def train_lstm(
    train_series, window_size, horizon, device, epochs=20, batch_size=32, lr=1e-3
):
    dataset = TimeSeriesDataset(train_series, window_size, horizon)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    model = LSTMRegressor(output_size=horizon).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    for epoch in range(epochs):
        losses = []
        for X, y in loader:
            X = X.unsqueeze(-1).to(device)
            y = y.to(device)
            optimizer.zero_grad()
            output = model(X)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {np.mean(losses):.4f}")
    return model


def forecast_lstm(model, input_series, window_size, horizon, device):
    model.eval()
    input_seq = (
        torch.tensor(input_series[-window_size:], dtype=torch.float32)
        .unsqueeze(0)
        .unsqueeze(-1)
        .to(device)
    )
    preds = []
    with torch.no_grad():
        for _ in range(horizon):
            out = model(input_seq)
            next_pred = out[0, 0].item()
            preds.append(next_pred)
            # Slide window
            input_seq = torch.cat([input_seq[:, 1:, :], out[:, :1, None]], dim=1)
    return np.array(preds)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    file_path = "data/cooling_load_calculated/Building_A_summary_table.csv"
    window_size = 48  # 2 days
    horizon = 720  # 30 days * 24 hours
    print("Preparing data...")
    train_series, test_series, test_index = prepare_data(
        file_path, window_size, horizon
    )
    print("Training LSTM...")
    model = train_lstm(
        train_series, window_size, horizon, device, epochs=30, batch_size=32, lr=1e-3
    )
    print("Forecasting...")
    preds = forecast_lstm(model, train_series, window_size, horizon, device)
    # Clip negative predictions
    preds = np.clip(preds, 0, None)
    # Evaluate
    y_true = test_series[:horizon]
    y_pred = preds[:horizon]

    # create dataframe with ground truth and predictions
    eval_df = pd.DataFrame(
        {
            "record_timestamp": test_index[:horizon],
            "actual": y_true,
            "predicted": y_pred,
        }
    )

    # write to csv
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(output_dir / "lstm_predictions.csv", index=False)

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nrmse = rmse / (y_true.max() - y_true.min())
    print(f"LSTM NRMSE: {nrmse:.4f}")


if __name__ == "__main__":
    main()
