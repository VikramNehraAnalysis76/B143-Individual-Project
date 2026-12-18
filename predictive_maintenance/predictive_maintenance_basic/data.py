import os

import numpy as np
import pandas as pd

DATA_PATH = "data/ai4i2020.csv"
COLUMNS = {
    "Type": "product_type",
    "Air temperature [K]": "air_temperature",
    "Process temperature [K]": "process_temperature",
    "Rotational speed [rpm]": "rotational_speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
    "Machine failure": "machine_failure",
}


def generate_synthetic(rows=10000, seed=42):
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=rows, p=[0.6, 0.3, 0.1])
    air = np.round(300 + rng.normal(0, 2, rows), 1)
    process = np.round(air + 10 + rng.normal(0, 1, rows), 1)
    torque = np.round(np.clip(rng.normal(40, 10, rows), 3.8, None), 1)
    base_speed = 1168 + rng.lognormal(np.log(390), 0.25, rows)
    speed = np.round(np.clip(base_speed * (40 / torque) ** 0.45, None, 2886)).astype(int)
    step = {"L": 5, "M": 3, "H": 2}
    wear = np.empty(rows, dtype=int)
    resets = rng.random(rows)
    current = 0
    for index, product in enumerate(types):
        current += step[product]
        if current >= 253 or resets[index] < 0.035:
            current = 0
        wear[index] = current
    power = torque * speed * 2 * np.pi / 60
    limit = np.where(types == "L", 11000, np.where(types == "M", 12000, 13000))
    wear_failure = (wear >= 200) & (wear <= 240) & (rng.random(rows) < 0.03)
    heat_failure = ((process - air) < 8.6) & (speed < 1380)
    power_failure = (power < 3500) | (power > 9000)
    strain_failure = wear * torque > limit
    random_failure = rng.random(rows) < 0.001
    failure = wear_failure | heat_failure | power_failure | strain_failure | random_failure
    frame = pd.DataFrame(
        {
            "air_temperature": air,
            "process_temperature": process,
            "rotational_speed": speed,
            "torque": torque,
            "tool_wear": wear,
            "product_type": types,
            "machine_failure": failure.astype(int),
        }
    )
    return frame.sample(frac=1, random_state=seed).reset_index(drop=True)


def load_data():
    if os.path.exists(DATA_PATH):
        raw = pd.read_csv(DATA_PATH)
        return raw[list(COLUMNS)].rename(columns=COLUMNS), "real AI4I 2020 file"
    return generate_synthetic(), "synthetic data"
