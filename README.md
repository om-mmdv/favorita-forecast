\# Store Sales Forecast (Favorita)



\*\*Live demo:\*\* https://favorita-forecast-dm.streamlit.app/



Forecasting total daily sales of an Ecuadorian retail chain 30 days ahead: baselines, Holt-Winters, SARIMA and gradient boosting with calendar features, evaluated with walk-forward validation, plus a Streamlit dashboard.



!\[Dashboard](assets/dashboard.png)



Dataset: Kaggle competition "Store Sales - Time Series Forecasting" (Favorita). Raw files are not included. 54 stores, 33 product families, 2013-01-01 to 2017-08-15. Sales are summed into one daily series (1,688 days).



\## Key ideas



\- The split is by time, never random: models learn only from the past.

\- Dec 25 is missing in the data (shops closed) and was filled with zero. Jan 1 has almost no sales. Both are handled as calendar features.

\- Boosting predicts the ratio of a day's sales to the mean of the 28 days before the forecast origin, which removes the trend from the task.



\## Results



Last 30-day window (2017-07-17 to 2017-08-15):



| Model | MAE | MAPE |

|---|---|---|

| Naive (last value) | 269,489 | 35.0% |

| Seasonal naive (last week) | 60,672 | 7.0% |

| Holt-Winters | 60,222 | 7.1% |

| SARIMA | 78,750 | 9.4% |

| Boosting (calendar) | 27,538 | 3.3% |



One window can be lucky, so 8 consecutive 30-day windows were evaluated:



| Model | Median MAPE | Median MAE | Windows won |

|---|---|---|---|

| Boosting | 6.3% | 53,468 | 6 of 8 |

| Holt-Winters | 7.6% | 68,739 | 2 of 8 |

| Seasonal naive | 8.5% | 80,170 | 0 of 8 |



Boosting is consistently a bit better than the baselines, not twice as good (3.3% was a favourable window). The mean MAPE is not reported: the window containing Jan 1 has errors above 300% because sales are close to zero.



!\[Walk-forward](assets/walkforward.png)



\## Project structure



```

src/

&#x20; data.py         loading, daily aggregation

&#x20; explore.py      trend, seasonality, holidays

&#x20; split.py        time-based split

&#x20; baseline.py     naive baselines and metrics

&#x20; classical.py    Holt-Winters, SARIMA

&#x20; boosting.py     boosting with calendar features

&#x20; walkforward.py  multi-window evaluation

&#x20; export.py       small files for the dashboard

app.py            Streamlit dashboard

```



\## Installation



```bash

git clone https://github.com/om-mmdv/favorita-forecast.git

cd favorita-forecast

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



Put train.csv and holidays\_events.csv into data/, then run: python -m src.baseline, classical, boosting, walkforward, export, and streamlit run app.py. The dashboard needs only data/daily\_sales.csv and data/forecast.csv, which are included.



\## Limitations



\- Only one winter window (Dec-Jan) was evaluated, so Christmas behaviour is not reliably measured.

\- Single-day boosting forecasts can show spikes (for example paydays); totals are more reliable than individual days.

\- No prediction intervals; SARIMA settings were not tuned.

\- Total sales across all stores hide differences between stores and families.

\- Oil price and promotions were not used.



\## Possible improvements



\- Forecast per store and family (hierarchical)

\- Prediction intervals (quantile boosting)

\- Tune SARIMA, add oil price and promotion features

