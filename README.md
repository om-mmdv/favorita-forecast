# Store Sales Forecast (Favorita)

**Live demo:** https://favorita-forecast-dm.streamlit.app/

Forecasting total daily sales of an Ecuadorian retail chain 30 days ahead: baselines, Holt-Winters, SARIMA and gradient boosting with calendar features, evaluated with walk-forward validation, plus a Streamlit dashboard.

![Dashboard](assets/dashboard.png)

## Results

Last 30-day window (2017-07-17 to 2017-08-15):

| Model | MAE | MAPE |
|---|---|---|
| Naive (last value) | 269,489 | 35.0% |
| Seasonal naive (last week) | 60,672 | 7.0% |
| Holt-Winters | 60,222 | 7.1% |
| SARIMA | 78,750 | 9.4% |
| Boosting (calendar) | 27,538 | 3.3% |

Eight consecutive 30-day windows (walk-forward):

| Model | Median MAPE | Median MAE | Windows won |
|---|---|---|---|
| Boosting | 6.3% | 53,468 | 6 of 8 |
| Holt-Winters | 7.6% | 68,739 | 2 of 8 |
| Seasonal naive | 8.5% | 80,170 | 0 of 8 |

Boosting is consistently a bit better than the baselines, not twice as good (3.3% was a favourable window). Mean MAPE is not reported: the window containing Jan 1 has errors above 300% because sales are close to zero.

![Walk-forward](assets/walkforward.png)

## Limitations

- Only one winter window (Dec-Jan) was evaluated.
- Single-day boosting forecasts can show spikes; totals are more reliable.
- No prediction intervals; SARIMA settings were not tuned.
- Oil price and promotions were not used.
