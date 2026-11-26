"""
Baseline forecasts for the sales series.

Run from the project folder:
    python -m src.baseline

Any better model must beat these to be worth using.
"""

import numpy as np

from src.split import get_split


def mae(y_true, y_pred):
    """Mean absolute error, in units of sales."""
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def mape(y_true, y_pred):
    """Mean absolute percentage error, in percent."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def naive_forecast(train, horizon):
    """Repeat the last known value."""
    return np.repeat(train.iloc[-1], horizon)


def seasonal_naive_forecast(train, horizon, period=7):
    """Repeat the last known week, cycling through weekdays."""
    last_week = train.iloc[-period:].to_numpy()
    return np.resize(last_week, horizon)


def weekday_mean_forecast(train, horizon, weeks=4):
    """Average of the same weekday over the last `weeks` weeks."""
    recent = train.iloc[-7 * weeks:].to_numpy().reshape(weeks, 7).mean(axis=0)
    return np.resize(recent, horizon)


def main():
    train, test = get_split()
    horizon = len(test)

    forecasts = {
        "Naive (last value)": naive_forecast(train, horizon),
        "Seasonal naive (last week)": seasonal_naive_forecast(train, horizon),
        "Weekday mean (4 weeks)": weekday_mean_forecast(train, horizon),
    }

    print(f"Test: {test.index.min().date()} to {test.index.max().date()}, "
          f"mean daily sales {test.mean():,.0f}\n")
    print(f"{'Model':28s} |      MAE |  MAPE")
    for name, pred in forecasts.items():
        print(f"{name:28s} | {mae(test, pred):8,.0f} | {mape(test, pred):4.1f}%")


if __name__ == "__main__":
    main()