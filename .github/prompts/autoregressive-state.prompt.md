# Autoregressive State Model for Building A Operational Data

## Objective
Build and evaluate autoregressive models to predict chilled water system states for Building A, optimizing for maximum prediction accuracy.

## Data Preparation
- **Feature Selection**: Extract all columns containing 'CHWFWR' (flow rate), 'CHWSWT' (supply water temp), or 'CHWRWT' (return water temp)
- **Data Quality**: 
  - Handle missing values using forward-fill or interpolation (document your choice)
  - Identify and address outliers using IQR or z-score methods
  - Ensure chronological sorting and consistent time intervals
- **Feature Engineering**: Consider creating derived features like temperature differentials (CHWRWT - CHWSWT) if beneficial
- **Stationarity**: Test for stationarity and apply differencing if needed

## Model Development Strategy
**Primary Approach**: Implement and compare multiple autoregressive models:
1. **Vector Autoregression (VAR)** - handles multivariate relationships well
2. **LSTM/GRU** - captures long-term dependencies 
3. **Linear AR model** - baseline for comparison
4. **Consider**: ARIMA, Prophet, or Transformer-based models if time permits

**Model Configuration**:
- Use walk-forward validation or time series cross-validation
- Tune hyperparameters (lag order, hidden units, etc.) systematically
- Split: 70% train, 15% validation, 15% test (or 80/20 if validation is handled via CV)

## Evaluation Framework
**Primary Metric**: NRMSE as specified in docs/COMPETITION_BRIEF.md
**Additional Metrics**: MAE, MAPE, directional accuracy
**Analysis Requirements**:
- Per-variable performance breakdown
- Performance across different time horizons (1-step, multi-step ahead)
- Residual analysis and autocorrelation checks
- Feature importance/coefficient interpretation where applicable

## Deliverables
1. **Performance Summary**: Tabular comparison of all models tested
2. **Visualizations**: 
   - Time series plots of predictions vs actuals for each variable
   - Residual plots and distribution analysis
   - Model comparison charts
3. **Implementation Details**: Document preprocessing steps, model architectures, and hyperparameter choices
4. **Insights**: Identify key predictive relationships and system dynamics observed

## Technical Considerations
- Handle potential multicollinearity between chilled water variables
- Consider seasonal patterns or operational schedules if evident
- Implement proper time series validation (no data leakage)
- Scale features appropriately for neural network models

**Success Criteria**: Achieve lowest possible NRMSE while maintaining interpretable and robust predictions across all target variables.