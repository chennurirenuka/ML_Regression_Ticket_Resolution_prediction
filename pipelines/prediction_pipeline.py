from config.config import BEST_MODEL_PATH
from models.predict import prepare_input
from utils.common import load_object

class PredictionPipeline:
    def __init__(self):
        self.model = load_object(BEST_MODEL_PATH)

    def predict(self, payload: dict) -> float:
        input_df = prepare_input(payload)
        prediction = self.model.predict(input_df)[0]
        return round(float(prediction), 4)
