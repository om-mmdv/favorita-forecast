"""
Walk-forward evaluation: several 30-day windows, each forecast from data
that ends right before the window.

Run from the project folder:
    python -m src.walkforward

Saves a comparison plot to assets/ and a results table to outputs/.
"""

import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.baseline import mae, mape, seasonal_naive_forecast
from src.boosting import HORIZON, boosting_forecast
from src.classical import clean_closed_days, holt_winters_forecast
from src.data import load_daily_total, load_holidays

N_WINDOWS = 8


def main():
    warnings.filterwarnings("ignore")
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("assets", exist_ok=True)

    daily = load_daily_total()
    holidays = load_holidays()
    national = holidays[(holidays["locale"] == "National")
                        & (~holidays["transferred"])]
    holiday_days = pd.DatetimeIndex(national["date"].drop_duplicates())

    rows = []
    for k in range(N_WINDOWS, 0, -1):
        end = len(daily) - (k - 1) * HORIZON
        train = daily.iloc[: end - HORIZON]
        test = daily.iloc[end - HORIZON: end]
        window = f"{test.index.min().date()}"

        # Windows containing Dec 25 / Jan 1 are marked: they are harder
        special = bool(((test.index.month == 12) & (test.index.day == 25)).any()
                       or ((test.index.month == 1) & (test.index.day == 1)).any())

        forecasts = {
            "Seasonal naive": seasonal_naive_forecast(train, HORIZON),
            "Holt-Winters": holt_winters_forecast(clean_closed_days(train), HORIZON),
            "Boosting": boosting_forecast(train, HORIZON, holiday_days),
        }
        for name, pred in forecasts.items():
            # MAPE is undefined on days with zero sales (Dec 25), so skip them
            keep = test.to_numpy() > 0
            rows.append({
                "window": window, "special": special, "model": name,
                "MAE": mae(test, pred),
                "MAPE": mape(test.to_numpy()[keep], pred[keep]),
            })
        print(f"Window starting {window} done")

    results = pd.DataFrame(rows)
    results.to_csv("outputs/walkforward.csv", index=False)

    summary = results.groupby("model")[["MAE", "MAPE"]].agg(["mean", "median"]).round(1)
    print("\n=== MAPE by window ===")
    print(results.pivot(index="window", columns="model", values="MAPE").round(1))
    print("\n=== Mean and spread over windows ===")
    print(summary)

    wins = (results.pivot(index="window", columns="model", values="MAPE")
            .idxmin(axis=1).value_counts())
    print("\n=== Windows won (lowest MAPE) ===")
    print(wins)

    pivot = results.pivot(index="window", columns="model", values="MAPE")
    pivot.plot(kind="bar", figsize=(10, 5), color=["#3b82f6", "#f97316", "#06b6d4"])
    plt.ylabel("MAPE, %")
    plt.xlabel("Window start")
    plt.title("Walk-forward: 30-day forecast error by window")
    plt.tight_layout()
    plt.savefig("assets/walkforward.png", dpi=150)
    plt.close()
    print("\nPlot saved to assets/walkforward.png")


if __name__ == "__main__":
    main()