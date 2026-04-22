from sklearn.linear_model import LinearRegression
from xgboost import XGBRegressor

from config.config import RANDOM_STATE

def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=250,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=RANDOM_STATE,
            objective="reg:squarederror",
        ),
    }
