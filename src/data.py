"""
Data loading for the Favorita sales forecast project.

Every other script gets its data from here, so loading and aggregation
live in one place.
"""

import os

import pandas as pd

DATA_DIR = "data"


def _path(name):
    path = os.path.join(DATA_DIR, name)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"File not found: {path}\n"
            "Download the Store Sales (Favorita) data from Kaggle "
            "and put the CSV files into data/."
        )
    return path


def load_train():
    """Raw sales: one row per date, store and product family."""
    return pd.read_csv(_path("train.csv"), parse_dates=["date"])


def load_daily_total(train=None):
    """
    Total sales per day across all stores and families.

    The calendar is made complete: days missing in the data (Dec 25,
    when stores are closed) are added with zero sales, so every day has
    a row and the series has a clean daily frequency.
    """
    train = load_train() if train is None else train
    daily = train.groupby("date")["sales"].sum()
    full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
    missing = full_range.difference(daily.index)
    daily = daily.reindex(full_range, fill_value=0.0)
    daily.index.name = "date"
    daily.attrs["missing_days"] = [d.date() for d in missing]
    return daily.rename("sales")


def load_holidays():
    """Holidays and events table."""
    return pd.read_csv(_path("holidays_events.csv"), parse_dates=["date"])


if __name__ == "__main__":
    # Quick self-check: run `python -m src.data`
    train = load_train()
    print(f"Raw rows: {len(train):,}")
    print(f"Stores: {train['store_nbr'].nunique()}, "
          f"families: {train['family'].nunique()}")
    print(f"Period: {train['date'].min().date()} to {train['date'].max().date()}")

    daily = load_daily_total(train)
    print(f"\nDaily points: {len(daily)}")
    print(f"Days missing in the raw data: {daily.attrs['missing_days']}")
    print(daily.describe().round(0))