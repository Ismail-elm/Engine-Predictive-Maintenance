import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    LSTM_FEATURES, add_rolling_features, add_test_rul, add_train_rul, build_sequences,
)


def make_engines(lengths):
    """Fake engines whose sensors all equal unit * 1000 + cycle."""
    rows = []
    for unit, length in lengths.items():
        for cycle in range(1, length + 1):
            row = {'unit_number': unit, 'time_in_cycles': cycle}
            row.update({col: float(unit * 1000 + cycle) for col in LSTM_FEATURES})
            rows.append(row)
    return pd.DataFrame(rows)


def test_train_rul_reaches_zero_at_failure():
    df = add_train_rul(make_engines({1: 3, 2: 5}))
    assert df['RUL'].tolist() == [2, 1, 0, 4, 3, 2, 1, 0]


def test_test_rul_ends_at_the_official_value():
    rul = pd.DataFrame({'unit_number': [1, 2], 'final_RUL': [10, 50]})
    df = add_test_rul(make_engines({1: 3, 2: 2}), rul)
    assert df['RUL'].tolist() == [12, 11, 10, 51, 50]
    assert 'final_RUL' not in df


def test_rolling_features_do_not_mix_engines():
    df = add_rolling_features(make_engines({1: 6, 2: 6}))
    second = df[df['unit_number'] == 2]
    assert second['moving_average_sensor_1'].iloc[0] == 2001
    assert second['rolling_std_sensor_1'].iloc[0] == 0
    # Mean of cycles 2 to 6
    assert second['moving_average_sensor_1'].iloc[-1] == 2004


def test_rolling_features_ignore_the_future():
    full = add_rolling_features(make_engines({1: 10}))
    cut = add_rolling_features(make_engines({1: 6}))
    pd.testing.assert_frame_equal(full.head(6), cut)


def test_sequences_shape_and_targets():
    X, y = build_sequences(add_train_rul(make_engines({1: 32, 2: 30})))
    assert X.shape == (4, 30, 24)
    assert y.tolist() == [2, 1, 0, 0]


def test_sequences_never_cross_engines():
    X, _ = build_sequences(add_train_rul(make_engines({1: 32, 2: 30})))
    units = X[:, :, 0] // 1000
    assert (units == units[:, :1]).all()
    assert np.all(np.diff(X[:, :, 0], axis=1) == 1)


@pytest.mark.parametrize('length, expected', [(29, 0), (30, 1), (31, 2)])
def test_sequences_need_30_cycles(length, expected):
    X, y = build_sequences(add_train_rul(make_engines({1: length})))
    assert len(X) == len(y) == expected
