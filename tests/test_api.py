from pathlib import Path

import joblib
import pandas as pd
import pytest
import tensorflow as tf
from fastapi.testclient import TestClient

from api.api import app
from src.preprocessing import LSTM_FEATURES

ROOT = Path(__file__).resolve().parent.parent
client = TestClient(app)


@pytest.fixture
def demo():
    return pd.read_csv(ROOT / 'notebooks' / 'demo_engine_34.csv')


def predict(df):
    return client.post('/predict', json={'sequence': df.to_dict('records')})


def test_prediction_matches_the_training_pipeline(demo):
    # Fails if the API and the training use a different feature order
    scaler = joblib.load(ROOT / 'models' / 'scaler.pkl')
    model = tf.keras.models.load_model(ROOT / 'models' / 'lstm_model.keras')
    X = scaler.transform(demo[LSTM_FEATURES].values).reshape(1, 30, 24)
    expected = model.predict(X, verbose=0).item()

    response = predict(demo)
    assert response.status_code == 200
    assert response.json()['prediction'] == pytest.approx(expected, rel=1e-4)


def test_demo_engine_is_urgent(demo):
    assert predict(demo).json()['prediction'] < 30


def test_cycle_order_does_not_matter(demo):
    shuffled = demo.sample(frac=1, random_state=0)
    assert predict(shuffled).json() == predict(demo).json()


def test_only_the_last_30_cycles_are_used(demo):
    older = demo.head(5).copy()
    older['time_in_cycles'] -= 100
    assert predict(pd.concat([older, demo])).json() == predict(demo).json()


def test_too_few_cycles(demo):
    response = predict(demo.head(29))
    assert response.status_code == 400
    assert '30 cycles' in response.json()['detail']


def test_missing_sensor(demo):
    assert predict(demo.drop(columns='sensor_21')).status_code == 422
