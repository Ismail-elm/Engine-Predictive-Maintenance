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
def full_demo():
    return pd.read_csv(ROOT / 'examples' / 'engine_34.csv')


@pytest.fixture
def demo(full_demo):
    return full_demo.tail(30)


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


def predict_history(df):
    return client.post('/predict-history', json={'sequence': df.to_dict('records')})


def test_history_has_one_prediction_per_cycle_from_the_30th(full_demo):
    history = predict_history(full_demo).json()['history']
    assert [point['cycle'] for point in history] == list(full_demo['time_in_cycles'][29:])


def test_history_matches_the_single_prediction(full_demo):
    shuffled = full_demo.sample(frac=1, random_state=0)
    history = {p['cycle']: p['prediction'] for p in predict_history(shuffled).json()['history']}
    for end in [30, 100, len(full_demo)]:
        expected = predict(full_demo.head(end)).json()['prediction']
        assert history[full_demo['time_in_cycles'].iloc[end - 1]] == pytest.approx(expected, rel=1e-3)


def test_history_needs_30_cycles(demo):
    assert predict_history(demo.head(29)).status_code == 400


def test_explanation_adds_up_to_the_prediction(full_demo):
    response = client.post('/explain', json={'sequence': full_demo.to_dict('records')})
    assert response.status_code == 200
    explanation = response.json()
    total = explanation['base_value'] + sum(c['contribution'] for c in explanation['contributions'])
    assert len(explanation['contributions']) == 24
    # SHAP values are estimated by sampling, so the match is not exact
    assert total == pytest.approx(predict(full_demo).json()['prediction'], abs=5)
