import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from src.data_processing_a import load_data
from pathlib import Path
import matplotlib.pyplot as plt


# Set random seeds for reproducibility
def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class TimeSeriesDataset(Dataset):
    def __init__(self, series, window_size, horizon, stride=1):
        self.series = series.astype(np.float32)
        self.window_size = window_size
        self.horizon = horizon
        self.stride = stride
        self.X, self.y = self.create_windows()

    def create_windows(self):
        X, y = [], []
        for i in range(
            0, len(self.series) - self.window_size - self.horizon + 1, self.stride
        ):
            X.append(self.series[i : i + self.window_size])
            y.append(
                self.series[i + self.window_size : i + self.window_size + self.horizon]
            )
        return np.array(X), np.array(y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class ImprovedLSTMRegressor(nn.Module):
    def __init__(
        self, input_size=1, hidden_size=128, num_layers=3, dropout=0.3, output_size=24
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # Bidirectional LSTM for better pattern recognition
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout,
            bidirectional=True,
        )

        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size * 2, num_heads=8, dropout=dropout, batch_first=True
        )

        # Output layers with residual connection
        self.fc1 = nn.Linear(hidden_size * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_size, output_size)
        self.activation = nn.GELU()

    def forward(self, x):
        # LSTM processing
        lstm_out, _ = self.lstm(x)

        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)

        # Take last time step
        out = attn_out[:, -1, :]

        # FC layers
        out = self.fc1(out)
        out = self.activation(out)
        out = self.dropout(out)
        out = self.fc2(out)

        return out


def prepare_data_with_scaling(file_path, window_size, horizon):
    df = load_data(file_path)
    df = df.resample("h").mean()
    cooling_cols = [c for c in df.columns if "cooling_load" in c]
    df["total_cooling_load"] = df[cooling_cols].sum(axis=1)

    # Split into train/test
    last = df.index.max()
    start = last - pd.Timedelta(days=30)
    test_idx = df.index >= start

    train_data = df[~test_idx]["total_cooling_load"].values
    test_data = df[test_idx]["total_cooling_load"].values

    # Scale data
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_data.reshape(-1, 1)).flatten()
    test_scaled = scaler.transform(test_data.reshape(-1, 1)).flatten()

    return train_scaled, test_scaled, scaler, df.index[test_idx]


def train_lstm_improved(
    train_series, window_size, horizon, device, epochs=50, batch_size=64, lr=1e-3
):
    # Use shorter horizon for training (24 hours) but predict multiple steps
    train_horizon = min(24, horizon)
    dataset = TimeSeriesDataset(train_series, window_size, train_horizon, stride=6)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ImprovedLSTMRegressor(output_size=train_horizon).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)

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

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            losses.append(loss.item())

        scheduler.step()

        if (epoch + 1) % 10 == 0:
            print(
                f"Epoch {epoch + 1}/{epochs}, Loss: {np.mean(losses):.4f}, LR: {scheduler.get_last_lr()[0]:.6f}"
            )

    return model


def forecast_lstm_improved(model, input_series, scaler, window_size, horizon, device):
    """Multi-step forecasting with overlapping predictions"""
    model.eval()

    all_predictions = []
    step_size = 24  # Predict 24 hours at a time
    current_input = input_series[-window_size:].copy()

    with torch.no_grad():
        for start_step in range(0, horizon, step_size):
            end_step = min(start_step + step_size, horizon)
            pred_length = end_step - start_step

            # Prepare input
            input_tensor = (
                torch.tensor(current_input, dtype=torch.float32)
                .unsqueeze(0)
                .unsqueeze(-1)
                .to(device)
            )

            # Predict
            pred = model(input_tensor)
            pred_values = pred[0, :pred_length].cpu().numpy()

            all_predictions.extend(pred_values)

            # Update input for next iteration (use some actual + some predicted)
            if len(all_predictions) < horizon:
                # Slide window forward
                current_input = np.concatenate([current_input[step_size:], pred_values])

    # Convert back to original scale
    predictions = np.array(all_predictions[:horizon])
    predictions_rescaled = scaler.inverse_transform(
        predictions.reshape(-1, 1)
    ).flatten()

    return np.clip(predictions_rescaled, 0, None)


def plot_results(test_series, predictions, test_index, scaler):
    """Plot the results for visualization"""
    # Convert test series back to original scale
    test_original = scaler.inverse_transform(test_series.reshape(-1, 1)).flatten()

    plt.figure(figsize=(15, 8))

    # Plot first 7 days for detailed view
    days_to_plot = 7 * 24
    plt.subplot(2, 1, 1)
    plt.plot(
        test_index[:days_to_plot],
        test_original[:days_to_plot],
        label="Actual",
        linewidth=2,
    )
    plt.plot(
        test_index[:days_to_plot],
        predictions[:days_to_plot],
        label="Predicted",
        linewidth=2,
        alpha=0.8,
    )
    plt.title("First 7 Days - Detailed View")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Plot all 30 days
    plt.subplot(2, 1, 2)
    plt.plot(test_index, test_original, label="Actual", linewidth=1)
    plt.plot(test_index, predictions, label="Predicted", linewidth=1, alpha=0.8)
    plt.title("Full 30 Days Forecast")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("results/lstm_forecast_comparison.png", dpi=300, bbox_inches="tight")
    plt.show()


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    file_path = "data/cooling_load_calculated/Building_A_summary_table.csv"
    window_size = 168  # 1 week
    horizon = 720  # 30 days * 24 hours

    print("Preparing data with scaling...")
    train_series, test_series, scaler, test_index = prepare_data_with_scaling(
        file_path, window_size, horizon
    )

    print("Training improved LSTM...")
    model = train_lstm_improved(
        train_series, window_size, horizon, device, epochs=100, batch_size=32, lr=1e-3
    )

    print("Forecasting...")
    predictions = forecast_lstm_improved(
        model, train_series, scaler, window_size, horizon, device
    )

    # Convert test series back to original scale for evaluation
    y_true = scaler.inverse_transform(test_series[:horizon].reshape(-1, 1)).flatten()
    y_pred = predictions[:horizon]

    # Create evaluation dataframe
    eval_df = pd.DataFrame(
        {
            "record_timestamp": test_index[:horizon],
            "actual": y_true,
            "predicted": y_pred,
        }
    )

    print(f"len(record_timestamp): {len(test_index[:horizon])}")
    print(f"len(actual): {len(y_true)}")
    print(f"len(predicted): {len(y_pred)}")

    # Save results
    output_dir = Path("results")
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_df.to_csv(output_dir / "lstm_improved_predictions.csv", index=False)

    # Calculate metrics
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    nrmse = rmse / (y_true.max() - y_true.min())
    mae = np.mean(np.abs(y_true - y_pred))

    print(f"Improved LSTM Results:")
    print(f"RMSE: {rmse:.2f}")
    print(f"NRMSE: {nrmse:.4f}")
    print(f"MAE: {mae:.2f}")

    # Plot results
    plot_results(
        test_series[:horizon], predictions[:horizon], test_index[:horizon], scaler
    )


if __name__ == "__main__":
    main()
