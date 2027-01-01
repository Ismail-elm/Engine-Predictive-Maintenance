from fastapi import FastAPI
from fastapi import HTTPException
from pydantic import BaseModel
import joblib
import shap
import pandas as pd
import tensorflow as tf
from pathlib import Path
from typing import List
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

WINDOW_SIZE = 30

app = FastAPI()
model_scaler = joblib.load(MODELS_DIR / "scaler.pkl")  # Load the scaler
model_ltsm = tf.keras.models.load_model(MODELS_DIR / "lstm_model.keras")

# Reference sequences for SHAP, saved by 05_explainability.ipynb
background = np.load(MODELS_DIR / "shap_background.npy")
explainer = shap.GradientExplainer(model_ltsm, background)
base_value = float(model_ltsm.predict(background, verbose=0).mean())

class Cycle(BaseModel):
    time_in_cycles: int
    op_setting_1: float
    op_setting_2: float
    op_setting_3: float
    sensor_1: float
    sensor_2: float
    sensor_3: float
    sensor_4: float
    sensor_5: float
    sensor_6: float
    sensor_7: float
    sensor_8: float
    sensor_9: float
    sensor_10: float
    sensor_11: float
    sensor_12: float
    sensor_13: float
    sensor_14: float
    sensor_15: float
    sensor_16: float
    sensor_17: float
    sensor_18: float
    sensor_19: float
    sensor_20: float
    sensor_21: float

class InputData(BaseModel):
    sequence: List[Cycle]


# Same order as during training
ordre = [
    "sensor_1",
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_5",
    "sensor_6",
    "sensor_7",
    "sensor_8",
    "sensor_9",
    "sensor_10",
    "sensor_11",
    "sensor_12",
    "sensor_13",
    "sensor_14",
    "sensor_15",
    "sensor_16",
    "sensor_17",
    "sensor_18",
    "sensor_19",
    "sensor_20",
    "sensor_21",
    "op_setting_1",
    "op_setting_2",
    "op_setting_3",
]

# Physical meaning of the sensors that change over time
SENSOR_NAMES = {
    "sensor_2": "LPC outlet temperature",
    "sensor_3": "HPC outlet temperature",
    "sensor_4": "LPT outlet temperature",
    "sensor_7": "HPC outlet pressure",
    "sensor_8": "Fan speed",
    "sensor_9": "Core speed",
    "sensor_11": "HPC outlet static pressure",
    "sensor_12": "Fuel flow ratio",
    "sensor_13": "Corrected fan speed",
    "sensor_14": "Corrected core speed",
    "sensor_15": "Bypass ratio",
    "sensor_17": "Bleed enthalpy",
    "sensor_20": "HPT coolant bleed",
    "sensor_21": "LPT coolant bleed",
}


def verification(l: list):
    l.sort(key = lambda c: c.time_in_cycles)
    if len(l) < 30:
        raise HTTPException(status_code=400, detail="Not enough cycles to make a prediction: 30 cycles are required")
    elif len(l) > 30:
        l = l[-30:]
    return l


@app.post("/predict")
def predict(data: InputData):
    cycles = data.sequence
    cycles = verification(cycles)

    data_list = []
    for cycle in cycles:
        cycle_dict = cycle.model_dump()
        valeurs = [cycle_dict[k] for k in ordre]
        data_list.append(valeurs)

    data_list_array = np.array(data_list)
    data_list_array = model_scaler.transform(data_list_array)
    data_list_array = data_list_array.reshape(1, data_list_array.shape[0], data_list_array.shape[1])
    prediction = model_ltsm.predict(data_list_array)
    prediction = prediction.item()
        
    return {
        "prediction" : prediction
    }


@app.post("/predict-history")
def predict_history(data: InputData):
    """One prediction per cycle, from the 30th cycle to the last one."""
    cycles = data.sequence
    verification(cycles)  # sorts the cycles and checks that there are enough of them

    values = np.array([[getattr(cycle, k) for k in ordre] for cycle in cycles])
    values = model_scaler.transform(values)
    windows = np.stack([values[i:i + WINDOW_SIZE] for i in range(len(values) - WINDOW_SIZE + 1)])
    predictions = model_ltsm.predict(windows).ravel()

    return {
        "history": [
            {"cycle": cycle.time_in_cycles, "prediction": float(prediction)}
            for cycle, prediction in zip(cycles[WINDOW_SIZE - 1:], predictions)
        ]
    }


@app.post("/explain")
def explain(data: InputData):
    """Contribution of each measurement to the prediction on the last 30 cycles (SHAP)."""
    cycles = verification(data.sequence)

    values = np.array([[getattr(cycle, k) for k in ordre] for cycle in cycles])
    window = model_scaler.transform(values).astype("float32")[np.newaxis]
    shap_values = np.array(explainer.shap_values(window, nsamples=4000, rseed=42))
    contributions = shap_values.reshape(WINDOW_SIZE, len(ordre)).sum(axis=0)  # sum over the 30 cycles

    return {
        "base_value": base_value,
        "contributions": [
            {"feature": k, "name": SENSOR_NAMES.get(k, k), "contribution": float(contribution)}
            for k, contribution in zip(ordre, contributions)
        ]
    }
