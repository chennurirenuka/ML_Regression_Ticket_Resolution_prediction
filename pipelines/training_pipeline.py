from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config.config import (
    ALL_FEATURES,
    BEST_MODEL_PATH,
    DATA_PATH,
    LINEAR_MODEL_PATH,
    METRICS_PATH,
    PREPROCESSOR_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    XGB_MODEL_PATH,
)
from models.evaluate import evaluate_model
from models.preprocess import build_preprocessor, load_data
from models.train import get_models
from utils.common import save_json, save_object
from utils.logger import get_logger

logger = get_logger(__name__)

class TrainingPipeline:
    def run(self):
        logger.info("Loading dataset")
        df = load_data(DATA_PATH)

        X = df[ALL_FEATURES]
        y = df[TARGET_COLUMN]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
        )

        preprocessor = build_preprocessor()
        save_object(PREPROCESSOR_PATH, preprocessor)

        metrics = {}
        best_model_name = None
        best_model_pipeline = None
        best_rmse = float("inf")

        for model_name, model in get_models().items():
            logger.info("Training model: %s", model_name)

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model),
                ]
            )

            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            result = evaluate_model(y_test, predictions)
            metrics[model_name] = result

            if model_name == "Linear Regression":
                save_object(LINEAR_MODEL_PATH, pipeline)
            else:
                save_object(XGB_MODEL_PATH, pipeline)

            if result["RMSE"] < best_rmse:
                best_rmse = result["RMSE"]
                best_model_name = model_name
                best_model_pipeline = pipeline

        metrics["best_model"] = best_model_name
        save_json(METRICS_PATH, metrics)
        save_object(BEST_MODEL_PATH, best_model_pipeline)

        logger.info("Training completed. Best model: %s", best_model_name)
        return metrics
