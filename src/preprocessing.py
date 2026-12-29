"""Preprocessing functions shared by the notebooks and the tests."""
import numpy as np

WINDOW_SIZE = 30
SENSOR_COLS = [f'sensor_{i}' for i in range(1, 22)]
OP_SETTING_COLS = ['op_setting_1', 'op_setting_2', 'op_setting_3']

# This order must match the one used in the API
LSTM_FEATURES = SENSOR_COLS + OP_SETTING_COLS


def add_train_rul(df):
    """Training engines run until failure, so the RUL is 0 at their last cycle."""
    df = df.copy()
    last_cycle = df.groupby('unit_number')['time_in_cycles'].transform('max')
    df['RUL'] = last_cycle - df['time_in_cycles']
    return df


def add_test_rul(df, rul):
    """Test engines still have `final_RUL` cycles left at their last cycle."""
    df = df.merge(rul, on='unit_number', how='left')
    last_cycle = df.groupby('unit_number')['time_in_cycles'].transform('max')
    df['RUL'] = df['final_RUL'] + last_cycle - df['time_in_cycles']
    return df.drop(columns='final_RUL')


def add_rolling_features(df, window=5):
    """Rolling mean and standard deviation of each sensor, computed per engine."""
    df = df.copy()
    for col in SENSOR_COLS:
        df[f'moving_average_{col}'] = df.groupby('unit_number')[col].transform(
            lambda x: x.rolling(window=window, min_periods=1).mean())
    for col in SENSOR_COLS:
        df[f'rolling_std_{col}'] = df.groupby('unit_number')[col].transform(
            lambda x: x.rolling(window=window, min_periods=1).std())
    # The std of a single value is NaN (first cycle of each engine)
    return df.fillna(0)


def build_sequences(df, window_size=WINDOW_SIZE):
    """Sliding windows of one engine; the target is the RUL at the last cycle."""
    sequences = []
    targets = []
    for unit in df['unit_number'].unique():
        engine_data = df[df['unit_number'] == unit].sort_values('time_in_cycles')
        engine_features = engine_data[LSTM_FEATURES].values
        engine_rul = engine_data['RUL'].values

        for start in range(len(engine_data) - window_size + 1):
            end = start + window_size
            sequences.append(engine_features[start:end])
            targets.append(engine_rul[end - 1])
    return np.array(sequences), np.array(targets)
