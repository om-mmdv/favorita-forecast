"""
Classical forecasting models: Holt-Winters and SARIMA.

Run from the project folder:
    python -m src.classical
"""

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from src.baseline import mae, mape, seasonal_naive_forecast
from src.split import get_split


def clean_closed_days(train):
    """
    Replace Dec 25 and Jan 1 (shops closed or almost closed) with the value
    of the same weekday one week earlier, so they do not distort the fit.
    """
    train = train.copy()
    closed = (((train.index.month == 12) & (train.index.day == 25))
              | ((train.index.month == 1) & (train.index.day == 1)))
    for date in train.index[closed]:
        previous = date - pd.Timedelta(days=7)
        if previous in train.index:
            train[date] = train[previous]
    return train


def holt_winters_forecast(train, horizon):
    """Additive trend (damped) and additive weekly seasonality."""
    model = ExponentialSmoothing(
        train.iloc[-730:],  # last two years are enough and faster
        trend="add", damped_trend=True,
        seasonal="add", seasonal_periods=7,
    ).fit()
    return model.forecast(horizon).to_numpy()


def sarima_forecast(train, horizon):
    """SARIMA(1,1,1)(1,1,1,7) on the last two years of data."""
    model = SARIMAX(
        train.iloc[-730:], order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
        enforce_stationarity=False, enforce_invertibility=False,
    ).fit(disp=False)
    return model.forecast(horizon).to_numpy()


def main():
    warnings.filterwarnings("ignore")
    train, test = get_split()
    horizon = len(test)
    cleaned = clean_closed_days(train)

    forecasts = {
        "Seasonal naive (last week)": seasonal_naive_forecast(train, horizon),
        "Holt-Winters": holt_winters_forecast(cleaned, horizon),
        "SARIMA": sarima_forecast(cleaned, horizon),
    }

    print(f"{'Model':28s} |      MAE |  MAPE")
    for name, pred in forecasts.items():
        print(f"{name:28s} | {mae(test, pred):8,.0f} | {mape(test, pred):4.1f}%")


if __name__ == "__main__":
    main()