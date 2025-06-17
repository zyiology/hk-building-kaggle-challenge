"""
Evaluation utilities for cooling load prediction models.
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


def nrmse(y_true, y_pred):
    """
    Computes Normalised Root Mean Square Error (NRMSE).
    Args:
        y_true (array-like): True values.
        y_pred (array-like): Predicted values.
    Returns:
        float: NRMSE score.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    denom = y_true.max() - y_true.min()
    if denom == 0:
        return 0.0 if np.allclose(y_true, y_pred) else np.nan
    return rmse / denom


def aggregate_cv_scores(scores):
    """
    Aggregates cross-validation scores (e.g., NRMSE) across folds.
    Args:
        scores (list or np.array): List of scores per fold.
    Returns:
        dict: mean, std, and all scores.
    """
    scores = np.array(scores)
    return {
        "mean": np.mean(scores),
        "std": np.std(scores),
        "all": scores.tolist(),
    }


def evaluate_and_log(y_true, y_pred, log_path=None, prefix="test"):
    """
    Evaluates predictions and optionally logs results.
    Args:
        y_true (array-like): True values.
        y_pred (array-like): Predicted values.
        log_path (str, optional): Path to log file.
        prefix (str): Prefix for log entries.
    Returns:
        float: NRMSE score.
    """
    score = nrmse(y_true, y_pred)
    msg = f"{prefix.upper()} NRMSE: {score:.5f}"
    print(msg)
    if log_path:
        with open(log_path, "a") as f:
            f.write(msg + "\n")
    return score


def plot_train_test_predictions(
    full_df: pd.DataFrame,
    train_idx,
    test_idx,
    y_pred,
    target_col="total_cooling_load",
    pred_label="Prediction",
    title="Cooling Load Forecast: Train/Test/Prediction Split",
    figsize=(15, 6),
    save_path=None,
):
    """
    Plots the full time series, highlighting train, test, and predicted values.
    Args:
        full_df (pd.DataFrame): DataFrame with datetime index and target_col.
        train_idx (pd.Index): Index (timestamps) for training data.
        test_idx (pd.Index): Index (timestamps) for test data.
        y_pred (array-like): Predicted values for test_idx.
        target_col (str): Name of the target column.
        pred_label (str): Label for predictions in legend.
        title (str): Plot title.
        figsize (tuple): Figure size.
        save_path (str, optional): If provided, saves the plot to this path.
    """
    plt.figure(figsize=figsize)
    # Ensure train_idx and test_idx are list-like (not single timestamp)
    train_idx = (
        pd.Index(train_idx) if not isinstance(train_idx, pd.Index) else train_idx
    )
    test_idx = pd.Index(test_idx) if not isinstance(test_idx, pd.Index) else test_idx
    # Plot full data as light gray background
    plt.plot(
        full_df.index,
        full_df[target_col],
        color="lightgray",
        label="Full Data",
        zorder=1,
    )
    # Plot train
    if len(train_idx) > 1:
        plt.scatter(
            full_df.loc[train_idx].index,
            full_df.loc[train_idx, target_col],
            color="tab:blue",
            label="Train",
            zorder=2,
        )
    # Plot test (ground truth)
    if len(test_idx) > 1:
        plt.scatter(
            full_df.loc[test_idx].index,
            full_df.loc[test_idx, target_col],
            color="tab:orange",
            label="Test (True)",
            zorder=3,
        )
    # Plot predictions
    if len(test_idx) == len(y_pred):
        plt.plot(
            full_df.loc[test_idx].index,
            y_pred,
            color="tab:red",
            linestyle="--",
            marker="o",
            label=pred_label,
            zorder=4,
        )
    plt.xlabel("Timestamp")
    plt.ylabel(target_col)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path)
        print(f"Plot saved to {save_path}")
    plt.show()
