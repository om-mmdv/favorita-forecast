"""
Exploratory analysis of the Favorita daily sales series.

Run from the project folder:
    python -m src.explore

Prints key facts and saves plots to assets/.
"""

import os

import matplotlib.pyplot as plt

from src.data import load_daily_total, load_holidays

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def plot_series(daily):
    """Daily sales with a 28-day rolling mean to show the trend."""
    plt.figure(figsize=(12, 5))
    plt.plot(daily.index, daily.values, color="#3b82f6", alpha=0.4, linewidth=0.8,
             label="Daily")
    plt.plot(daily.index, daily.rolling(28, center=True).mean(), color="#f97316",
             linewidth=2, label="28-day average")
    plt.ylabel("Total sales (units)")
    plt.title("Daily sales, all stores and families")
    plt.legend()
    plt.tight_layout()
    plt.savefig("assets/daily_sales.png", dpi=150)
    plt.close()


def plot_weekday(daily):
    """Average sales by weekday, relative to the overall mean."""
    by_day = daily.groupby(daily.index.day_of_week).mean() / daily.mean()
    plt.figure(figsize=(7, 4))
    plt.bar(DAY_NAMES, by_day.values, color="#3b82f6")
    plt.axhline(1, color="#f97316", linestyle="--")
    plt.ylabel("Relative to the average day")
    plt.title("Weekly pattern")
    plt.tight_layout()
    plt.savefig("assets/weekday_pattern.png", dpi=150)
    plt.close()
    return by_day


def plot_month(daily):
    """Average daily sales by month, relative to each year's mean."""
    yearly_mean = daily.groupby(daily.index.year).transform("mean")
    by_month = (daily / yearly_mean).groupby(daily.index.month).mean()
    plt.figure(figsize=(8, 4))
    plt.bar(by_month.index, by_month.values, color="#06b6d4")
    plt.axhline(1, color="#f97316", linestyle="--")
    plt.xlabel("Month")
    plt.ylabel("Relative to the year average")
    plt.title("Yearly pattern")
    plt.tight_layout()
    plt.savefig("assets/monthly_pattern.png", dpi=150)
    plt.close()
    return by_month


def main():
    os.makedirs("assets", exist_ok=True)
    daily = load_daily_total()
    holidays = load_holidays()

    print("=== Yearly mean of daily sales ===")
    print(daily.groupby(daily.index.year).mean().round(0))

    print("\n=== Lowest 8 days (sales close to zero = shops closed) ===")
    print(daily.nsmallest(8))

    print("\n=== Weekday pattern (1.0 = average day) ===")
    by_day = plot_weekday(daily)
    for name, value in zip(DAY_NAMES, by_day.values):
        print(f"  {name}: {value:.2f}")

    by_month = plot_month(daily)
    print("\n=== Month pattern: top 3 and bottom 3 ===")
    print(by_month.sort_values().round(2).iloc[[0, 1, 2, -3, -2, -1]])

    # Holiday effect: compare holiday days with the 7 days around them
    national = holidays[(holidays["locale"] == "National")
                        & (~holidays["transferred"])]
    days = national["date"].drop_duplicates()
    days = days[days.isin(daily.index)]
    baseline = daily.rolling(15, center=True).mean()
    effect = (daily[days] / baseline[days]).dropna()
    print(f"\n=== National holidays: {len(effect)} days, "
          f"median sales vs 15-day average: {effect.median():.2f} ===")

    plot_series(daily)
    print("\nPlots saved to assets/")


if __name__ == "__main__":
    main()