"""
Gradient boosting forecast with calendar features.

Run from the project folder:
    python -m src.boosting

For every day d we predict ratio = sales(d) / level, where
level = mean of the 28 days BEFORE the forecast origin. Training samples
are built for many past origins with a 30-day horizon, so the test
setting (forecast 30 days ahead from a fixed origin) is imitated exactly
and nothing from the future leaks in.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from src.baseline import mae, mape, seasonal_naive_forecast
from src.data import load_holidays
from src.split import get_split

HORIZON = 30
LEVEL_DAYS = 28


def calendar_features(dates, holiday_days):
    """Features that are known in advance for any future date."""
    return pd.DataFrame({
        "weekday": dates.day_of_week,
        "day": dates.day,
        "month": dates.month,
        "is_holiday": dates.isin(holiday_days).astype(int),
        "is_dec25": ((dates.month == 12) & (dates.day == 25)).astype(int),
        "is_jan1": ((dates.month == 1) & (dates.day == 1)).astype(int),
        "is_payday": ((dates.day == 15) | dates.is_month_end).astype(int),
    }, index=dates)


def build_samples(series, origins, holiday_days):
    """For each origin, one row per day of the next HORIZON days."""
    frames = []
    for origin in origins:
        history = series.loc[:origin]
        level = history.iloc[-LEVEL_DAYS:].mean()
        last_week = history.iloc[-7:].to_numpy()
        future = series.loc[origin + pd.Timedelta(days=1):
                            origin + pd.Timedelta(days=HORIZON)]
        if len(future) < HORIZON:
            continue
        X = calendar_features(future.index, holiday_days)
        X["step"] = np.arange(1, HORIZON + 1)
        X["last_week_ratio"] = np.resize(last_week, HORIZON) / level
        X["target"] = future.to_numpy() / level
        X["level"] = level
        frames.append(X)
    return pd.concat(frames)


def boosting_forecast(train, horizon, holiday_days, seed=42):
    """Train on past origins of `train`, forecast `horizon` days after it."""
    origins = train.index[LEVEL_DAYS + 7: -HORIZON: 3]  # every 3rd day
    samples = build_samples(train, origins, holiday_days)
    features = [c for c in samples.columns if c not in ("target", "level")]

    model = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, early_stopping=False,
        random_state=seed)
    model.fit(samples[features], samples["target"])

    origin = train.index[-1]
    level = train.iloc[-LEVEL_DAYS:].mean()
    future_dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon)
    X = calendar_features(future_dates, holiday_days)
    X["step"] = np.arange(1, horizon + 1)
    X["last_week_ratio"] = np.resize(train.iloc[-7:].to_numpy(), horizon) / level
    return model.predict(X[features]) * level


def main():
    train, test = get_split()
    horizon = len(test)
    holidays = load_holidays()
    national = holidays[(holidays["locale"] == "National")
                        & (~holidays["transferred"])]
    holiday_days = pd.DatetimeIndex(national["date"].drop_duplicates())

    forecasts = {
        "Seasonal naive (last week)": seasonal_naive_forecast(train, horizon),
        "Boosting (calendar)": boosting_forecast(train, horizon, holiday_days),
    }
    print(f"{'Model':28s} |      MAE |  MAPE")
    for name, pred in forecasts.items():
        print(f"{name:28s} | {mae(test, pred):8,.0f} | {mape(test, pred):4.1f}%")


if __name__ == "__main__":
    main()