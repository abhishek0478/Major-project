
import sys
from pathlib import Path

import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
)

from src.logger import get_logger
from src.exception import CustomException
from src.utils import save_object


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "xgboost_model.pkl"
FEATURE_PATH = ROOT_DIR / "models" / "feature_columns.pkl"

logger = get_logger(__name__)


class ModelTrainer:

    def initiate_model_trainer(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test
    ):

        try:
            logger.info("Starting XGBoost model training")

            # Define the final XGBoost model
            model = make_pipeline(
                SimpleImputer(strategy="median"),
                XGBClassifier(
                    n_estimators=100,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1
                )
            )

            # Train model
            model.fit(X_train, y_train)

            logger.info("XGBoost model training completed")

            # Select threshold using validation data
            validation_probabilities = model.predict_proba(X_val)[:, 1]

            threshold = 0.35

            validation_predictions = (
                validation_probabilities >= threshold
            ).astype(int)

            validation_f1 = f1_score(
                y_val,
                validation_predictions
            )

            logger.info(
                f"Selected threshold: {threshold}"
            )

            logger.info(
                f"Validation F1 Score: {validation_f1:.4f}"
            )

            # Evaluate on untouched test data
            test_probabilities = model.predict_proba(X_test)[:, 1]

            test_predictions = (
                test_probabilities >= threshold
            ).astype(int)

            metrics = {
                "accuracy": accuracy_score(
                    y_test, test_predictions
                ),
                "precision": precision_score(
                    y_test, test_predictions, zero_division=0
                ),
                "recall": recall_score(
                    y_test, test_predictions, zero_division=0
                ),
                "f1_score": f1_score(
                    y_test, test_predictions, zero_division=0
                ),
                "pr_auc": average_precision_score(
                    y_test, test_probabilities
                )
            }

            cm = confusion_matrix(
                y_test,
                test_predictions
            )

            logger.info(f"Test metrics: {metrics}")
            logger.info(f"Confusion matrix:\n{cm}")

            # Save model and feature columns
            save_object(MODEL_PATH, model)

            feature_columns = list(X_train.columns)
            save_object(FEATURE_PATH, feature_columns)

            logger.info("Model and feature columns saved successfully")

            return {
                "model": model,
                "threshold": threshold,
                "validation_f1": validation_f1,
                "test_metrics": metrics,
                "confusion_matrix": cm
            }

        except Exception as e:
            logger.exception("Model training failed")
            raise CustomException(e, sys)
