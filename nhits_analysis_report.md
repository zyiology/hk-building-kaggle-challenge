N-HiTS Model Analysis Report

## Potential Issues and Areas for Investigation

Based on the N-HiTS paper abstract and the provided codebase, here are potential reasons for the model not converging and areas to investigate:

**1. Data Preprocessing and Feature Engineering:**

*   **Insufficient Series Length:** The N-HiTS model, especially with its hierarchical structure, might require longer time series for effective learning of patterns at different frequencies. The current `MIN_SERIES_LENGTH` is 48 (2 * horizon). While this covers the immediate need for one forecast window, it might be too short for the model to learn underlying trends and seasonalities, especially if `input_size` is also relatively small or if there are multiple seasonality layers in N-HiTS.
    *   *Recommendation:* Experiment with increasing `MIN_SERIES_LENGTH` significantly, perhaps to several multiples of the longest seasonality expected or the `input_size`.
*   **Handling of Gaps (NaNs):**
    *   `split_series_at_gaps`: Splits series if gaps are longer than `GAP_THRESHOLD` (24 hours) and then forward-fills. While this handles long gaps, the forward filling for shorter gaps might introduce artificial plateaus if the gaps are still substantial.
    *   `handle_weather_missing_timestamps`: Linearly interpolates weather data for gaps up to `WEATHER_GAP_INTERPOLATE_THRESHOLD` (1 hour) and forward-fills the rest. Linear interpolation might not be optimal for all weather variables.
    *   *Recommendation:* Review the impact of ffill/interpolation. Consider more sophisticated imputation techniques if appropriate for the data characteristics (e.g., seasonal decomposition and interpolation of residuals). Ensure that the `futr_exog_list` (weather features) provided to `NHITS` during training and prediction are complete and accurately represent future conditions. Missing or poorly imputed future exogenous variables can severely degrade performance.
*   **Zero Value Handling (`filter_series_by_data_quality`):**
    *   Trims leading/trailing zeros.
    *   Discards series with internal zero stretches > `MAX_INTERNAL_ZEROS` (7 * 24 hours).
    *   This seems reasonable, but ensure that "zero" genuinely means missing or no activity, not a valid low reading. If zero is a valid reading, this could be removing useful data.
    *   *Recommendation:* Verify the meaning of zero values in the context of chilled water demand.
*   **Stationarity:** The N-HiTS paper doesn't explicitly state requirements for stationarity, but deep learning models often benefit from or implicitly learn to handle non-stationarity through differencing or other means. The current preprocessing doesn't appear to apply differencing.
    *   *Recommendation:* Analyze the stationarity of the time series. If they are highly non-stationary, consider applying differencing (and inverting it for forecasts) or ensure the N-HiTS model's `n_stacks` and `n_blocks` are configured to potentially handle this. The paper mentions N-HiTS "decomposing the input signal," which might inherently handle some non-stationarity.
*   **Normalization/Scaling:** The `neuralforecast` library typically handles normalization internally. However, the *range* of values for `y` and exogenous variables can still impact training.
    *   *Recommendation:* Check the scale of the target variable `y` and exogenous features. If they are on vastly different scales or have extreme outliers, consider applying transformations like log transform (if data is positive and skewed) or robust scaling before feeding to `NeuralForecast`. Ensure any scaling applied is invertible for the final predictions.
*   **Exogenous Features (`futr_exog_list`, `stat_exog_list`):**
    *   `futr_exog_list`: `Config.WEATHER_COLUMNS_TO_USE`. Ensure these are indeed predictive and that their future values are accurately known or forecasted. Errors in future exogenous variables will lead to poor model forecasts.
    *   `stat_exog_list`: `site_type_list`. These are static one-hot encoded features. This is good.
    *   *Recommendation:* Verify the quality and relevance of weather data. Ensure no look-ahead bias is introduced with future exogenous features during training (i.e., using future information that wouldn't be available at prediction time). `NeuralForecast` is generally good at handling this, but it's worth double-checking data preparation logic.

**2. Model Configuration (`Config.NHITS_MODEL_CONFIG`):**

*   **`input_size`:** The user mentioned expanding this up to 12 months. This is a crucial parameter. It defines how much historical context the model uses.
    *   The paper's hierarchical nature means different stacks might operate on different resampled versions of this input.
    *   *Recommendation:* The optimal `input_size` often depends on the longest seasonality in the data. If daily (24h), weekly (24*7h), and annual (24*365h) seasonalities are present, `input_size` should ideally be large enough to capture at least one full cycle of the dominant longer seasonalities. 12 months seems like a reasonable attempt. Ensure this is correctly passed to the `NHITS` model.
*   **`n_stacks` and `n_blocks`:** These define the depth and width of the hierarchical interpolation. The paper suggests these are key to its performance.
    *   *Recommendation:* The default values in `neuralforecast` might not be optimal for this specific dataset. Experiment with different values. The paper might provide guidance or ablation studies on these. More stacks can help capture components at different frequencies.
*   **`mlp_units`:** The size of the MLPs within each block.
    *   *Recommendation:* Adjusting the complexity here (e.g., `[[512, 512], [512, 512], [512, 512]]` if `n_stacks=3`) can impact learning capacity.
*   **`pooling_mode`, `interpolation_mode`:** The paper highlights "hierarchical interpolation" and "multi-rate data sampling." These correspond to `interpolation_mode` (e.g., 'linear', 'bicubic') and `pooling_mode` (e.g., 'max', 'average').
    *   *Recommendation:* Ensure these are set according to the paper's recommendations or experiment with alternatives. The defaults in `neuralforecast` are usually sensible starting points based on the paper.
*   **`dropout`:** Regularization to prevent overfitting.
    *   *Recommendation:* If validation loss is high and training loss is low, overfitting might be an issue. If both are high, underfitting (model not complex enough or not learning) is more likely. Adjust dropout accordingly.
*   **`activation`:** Activation function.
    *   *Recommendation:* Usually 'relu' or 'selu' (as in the paper) are good choices.
*   **`learning_rate`:** Crucial for convergence.
    *   *Recommendation:* If loss explodes or oscillates wildly, the learning rate might be too high. If it decreases very slowly, it might be too low. Implement a learning rate finder or scheduler if not already using one (e.g., `auto_lr_find=True` in `Trainer`, or `ReduceLROnPlateau` callback). The user mentioned that `pytorch_lightning.Trainer(auto_lr_find=True)` was commented out. This could be a significant factor.
*   **`loss`:** The loss function. `MAE` is often used for time series. `MSE` (default in `NHITS` class) penalizes larger errors more.
    *   *Recommendation:* The choice of loss function should align with the evaluation metric (MAE in this case). `neuralforecast.models.NHITS` uses `torch.nn.MSELoss()` by default. Consider using `MAELoss` if MAE is the primary metric.
*   **`max_epochs`:** Number of training epochs.
    *   *Recommendation:* If the model hasn't converged, it might simply need more training time. Monitor validation loss plots to see if it's still decreasing.
*   **`batch_size` and `accumulate_grad_batches`:** The user mentioned increasing batch size to 32 via accumulated gradients.
    *   *Recommendation:* This is a valid strategy. Ensure the effective batch size is appropriate. Very small batches can lead to noisy gradients, while very large ones can generalize poorly or be slow.

**3. Training Process:**

*   **`val_size_for_fit` in `train_nhits_model`:** This is set to `Config.HORIZON`. This means the validation set used *during* `nf.fit()` is only `HORIZON` steps long for each series. This might be too short to get a stable estimate of generalization performance, especially if `HORIZON` itself is small.
    *   *Recommendation:* Consider increasing `val_size_for_fit` to a larger multiple of `HORIZON` (e.g., `5 * Config.HORIZON`) or a fixed number of days/weeks to get a more reliable validation loss during training. This will take more data from the end of `train_df` for validation during fit.
*   **Data Splitting (`prepare_data_splits`):**
    *   The split is done by `unique_id` first (main vs. generalization), then each series is split into train/test by taking the last `horizon` points as test.
    *   This is a standard approach. Ensure that `generalization_ids` are truly "unseen" by the model during the main training phase.
*   **Optimizer:** `NeuralForecast` uses AdamW by default. This is generally a good choice.
*   **Early Stopping:** `NeuralForecast` includes early stopping by default, monitoring validation loss.
    *   *Recommendation:* Check the logs for early stopping messages. If it's stopping too early, the patience might need adjustment, or the model isn't learning effectively on the validation set.

**4. Evaluation and Interpretation:**

*   **"Very large validation losses":** This is the core symptom.
    *   *Recommendation:*
        *   **Benchmark:** Compare against a naive forecast (e.g., predict last known value, or seasonal naive). If NHITS is worse than naive, there's a fundamental issue.
        *   **Plotting:** The user mentioned plotting results and predictions looking wrong. Plot predictions vs. actuals for a few individual series from the validation set. Look for:
            *   Bias (always over/under predicting).
            *   Inability to capture seasonality or trend.
            *   Predictions being flat or nonsensical.
        *   **Loss Curve:** Plot training and validation loss over epochs. This is critical.
            *   If training loss decreases but validation loss increases/stagnates: Overfitting.
            *   If both are high and flat: Underfitting or learning problem (e.g., LR too low, data issue).
            *   If validation loss is erratic: Validation set might be too small or unrepresentative, or batch size too small leading to noisy updates.
*   **`evaluate_model_on_set`:**
    *   The history `df` for prediction is `train_df` for the main test set, and `gen_train_df` for the generalization test set. This seems correct.
    *   It merges predictions with ground truth. Ensure this merge is happening correctly and not dropping data or misaligning timestamps.

**5. N-HiTS Specifics (from paper understanding):**

*   **Hierarchical Interpolation:** N-HiTS works by forecasting components of the signal at different frequencies and then summing them up. If some levels of this hierarchy are not learning correctly, the overall forecast will be poor.
    *   *Recommendation:* This is hard to debug directly without inspecting internal model states. However, ensuring sufficient `input_size` to capture various frequencies and appropriate `n_stacks` is key.
*   **Smoothness Assumption:** The paper mentions the hierarchical interpolation can approximate long horizons "in the presence of smoothness."
    *   *Recommendation:* If the underlying time series are extremely noisy or have very sharp, unpredictable changes without clear patterns, the model might struggle more. Preprocessing to smooth the series (e.g., moving average) could be a *last resort*, as it can also remove valuable information.
*   **Multi-rate Data Sampling:** Each stack in N-HiTS can operate on a downsampled version of the input.
    *   *Recommendation:* This is an internal mechanism. Issues here would likely manifest as the model failing to capture patterns at certain frequencies.

**Initial Actionable Steps from the Report:**

1.  **Plot Loss Curves:** Generate and inspect training and validation loss curves from `nf.fit()`. This is the most critical first diagnostic.
2.  **Learning Rate:** Re-enable or implement `auto_lr_find` or experiment systematically with different learning rates.
3.  **`val_size_for_fit`:** Increase the validation set size used during `nf.fit()` for more stable validation loss.
4.  **`input_size` and `NHITS_MODEL_CONFIG`:** Review `input_size` in conjunction with `n_stacks`, `n_blocks`, and `mlp_units`. Start with simpler configurations if unsure, then gradually increase complexity.
5.  **Loss Function:** Ensure the loss function in `NHITS` (e.g., `loss=torch.nn.L1Loss()` for MAE) aligns with the primary evaluation metric.
6.  **Data Quality/Scaling:** Double-check the scale of `y` and exogenous features. Consider simple scaling if ranges are extreme. Plot a few raw series to confirm they look reasonable.

This report should provide a structured way to approach debugging the convergence issues.
