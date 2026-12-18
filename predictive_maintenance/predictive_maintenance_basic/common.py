import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

NUMERIC = ["air_temperature", "process_temperature", "rotational_speed", "torque", "tool_wear"]
CATEGORICAL = ["product_type"]
ENGINEERED = ["mechanical_power", "temperature_differential", "wear_torque_strain"]
FEATURES = NUMERIC + CATEGORICAL
THRESHOLD = 0.35
MEDIUM_THRESHOLD = 0.15
MODEL_PATH = "model.joblib"


def add_features(frame):
    out = frame.copy()
    out["mechanical_power"] = out["torque"] * out["rotational_speed"] * 2 * np.pi / 60
    out["temperature_differential"] = out["process_temperature"] - out["air_temperature"]
    out["wear_torque_strain"] = out["tool_wear"] * out["torque"]
    return out


def build_pipeline(model):
    preprocess = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC + ENGINEERED),
            ("categorical", OneHotEncoder(categories=[["L", "M", "H"]]), CATEGORICAL),
        ]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(add_features)),
            ("preprocess", preprocess),
            ("model", model),
        ]
    )


def risk_level(probability):
    if probability >= THRESHOLD:
        return "HIGH"
    if probability >= MEDIUM_THRESHOLD:
        return "MEDIUM"
    return "LOW"
