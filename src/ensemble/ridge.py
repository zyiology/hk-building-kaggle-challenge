from sklearn.linear_model import RidgeCV
import joblib
import logging

logger = logging.getLogger(__name__)


def train_ridge(X_ab, y_ab, ridge_param_grid, ridge_default_params):
    # Initialize the RidgeCV model with the provided parameters
    ridge_model = RidgeCV(
        **ridge_default_params,
    )

    # Train the model
    logger.info("Training Ridge Regression model...")
    ridge_model.fit(X_ab, y_ab)

    logger.info("Ridge Regression model trained successfully.")

    return ridge_model
