from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv('RUN_WITHOUT_API', '1')  # no API server needed
    return AppTest.from_file(str(ROOT / 'dashboard' / 'app.py'), default_timeout=60).run()


def upload(app, df):
    app.file_uploader[0].upload('engine.csv', df.to_csv(index=False).encode(), 'text/csv')
    return app.run()


def test_nothing_is_predicted_before_a_choice(app):
    assert not app.exception
    assert not app.metric


@pytest.mark.parametrize('unit, status', [(73, 'success'), (98, 'warning'), (34, 'error')])
def test_examples_get_the_announced_status(app, unit, status):
    app.button(key=f'engine_{unit}').click().run()
    assert not app.exception
    assert len(app.get(status)) == 1
    assert len(app.metric) == 2  # predicted and actual RUL


def test_an_uploaded_file_replaces_the_example(app):
    app.button(key='engine_73').click().run()
    upload(app, pd.read_csv(ROOT / 'examples' / 'engine_34.csv'))
    assert len(app.error) == 1 and 'Urgent' in app.error[0].value
    assert len(app.metric) == 1  # the actual RUL is unknown


def test_invalid_files_are_explained(app):
    df = pd.read_csv(ROOT / 'examples' / 'engine_34.csv')
    assert 'At least 30' in upload(app, df.head(10)).error[0].value
    assert 'sensor_4' in upload(app, df.drop(columns='sensor_4')).error[0].value
    assert not app.metric
