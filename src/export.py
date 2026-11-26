"""
Export small files for the dashboard.

Run from the project folder:
    python -m src.export

Writes data/daily_sales.csv (history) and data/forecast.csv (30-day forecast
from the end of the data, by three models), so the dashboard works without
the 120 MB original dataset.
"""

import warnings

import pandas as pd

from src.baseline import seasonal_naive_forecast
from src.boosting import HORIZON, boosting_forecast
from src.classical import clean_closed_days, holt_winters_forecast
from src.data import load_daily_total, load_holidays


def main():
    warnings.filterwarnings("ignore")
    daily = load_daily_total()
    holidays = load_holidays()
    national = holidays[(holidays["locale"] == "National")
                        & (~holidays["transferred"])]
    holiday_days = pd.DatetimeIndex(national["date"].drop_duplicates())

    future = pd.date_range(daily.index[-1] + pd.Timedelta(days=1), periods=HORIZON)
    forecast = pd.DataFrame({
        "date": future,
        "Boosting": boosting_forecast(daily, HORIZON, holiday_days),
        "Holt-Winters": holt_winters_forecast(clean_closed_days(daily), HORIZON),
        "Seasonal naive": seasonal_naive_forecast(daily, HORIZON),
    })

    daily.rename("sales").to_csv("data/daily_sales.csv", index_label="date")
    forecast.round(0).to_csv("data/forecast.csv", index=False)
    print(f"Saved {len(daily)} history rows and {len(forecast)} forecast rows")


if __name__ == "__main__":
    main()