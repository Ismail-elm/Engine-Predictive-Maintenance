from fastapi import FastAPI
from fastapi import HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import tensorflow as tf
from pathlib import Path
from typing import List
import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

app = FastAPI()
model_scaler = joblib.load(MODELS_DIR / "scaler.pkl")  # Load the scaler
model_ltsm = tf.keras.models.load_model(MODELS_DIR / "lstm_model.keras")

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
        "op_setting_3"
    ]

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



