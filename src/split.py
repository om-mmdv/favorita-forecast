"""
Time-based split for the sales series.

The test set is the LAST `HORIZON` days. The model may only learn from the
days before it, so there is no leak from the future.
"""

from src.data import load_daily_total

HORIZON = 30  # days to forecast


def get_split(horizon=HORIZON):
    """Returns train, test (pandas Series with a daily index)."""
    daily = load_daily_total()
    return daily.iloc[:-horizon], daily.iloc[-horizon:]


if __name__ == "__main__":
    train, test = get_split()
    print(f"Train: {train.index.min().date()} to {train.index.max().date()} "
          f"({len(train)} days)")
    print(f"Test:  {test.index.min().date()} to {test.index.max().date()} "
          f"({len(test)} days)")