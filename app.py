"""
Sales forecast dashboard (Streamlit).

Run from the project folder:
    streamlit run app.py
"""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COLORS = {"Boosting": "#06b6d4", "Holt-Winters": "#f97316", "Seasonal naive": "#8fa3c4"}

st.set_page_config(page_title="Sales forecast", page_icon="📈", layout="wide")


@st.cache_data
def load():
    history = pd.read_csv("data/daily_sales.csv", parse_dates=["date"], index_col="date")
    forecast = pd.read_csv("data/forecast.csv", parse_dates=["date"], index_col="date")
    return history["sales"], forecast


history, forecast = load()

st.sidebar.header("Settings")
models = st.sidebar.multiselect("Models", list(forecast.columns), default=["Boosting"])
horizon = st.sidebar.slider("Forecast horizon, days", 7, 30, 30)
history_days = st.sidebar.slider("History to show, days", 60, 730, 180, 30)

st.title("Store Sales Forecast")
st.caption("Favorita (Ecuador), total sales of all stores and product families. "
           "30-day forecast from the end of the data (2017-08-15).")

recent = history.iloc[-history_days:]
fig = go.Figure()
fig.add_trace(go.Scatter(x=recent.index, y=recent.values, name="Actual",
                         line=dict(color="#3b82f6", width=2)))
for name in models:
    part = forecast[name].iloc[:horizon]
    fig.add_trace(go.Scatter(x=part.index, y=part.values, name=name,
                             line=dict(color=COLORS[name], width=2, dash="dash")))
fig.update_layout(height=450, paper_bgcolor="rgba(0,0,0,0)",
                  plot_bgcolor="rgba(0,0,0,0)", font=dict(color="#e6edf7"),
                  yaxis_title="Units sold per day", margin=dict(l=10, r=10, t=10, b=10))
st.plotly_chart(fig, use_container_width=True)

cols = st.columns(len(models) or 1)
for col, name in zip(cols, models):
    col.metric(f"{name}: total, {horizon} days", f"{forecast[name].iloc[:horizon].sum():,.0f}")

st.info("Walk-forward over 8 windows: median MAPE 6.3% for boosting, 7.6% for "
        "Holt-Winters, 8.5% for seasonal naive. The December-January window "
        "is much harder for all models. No prediction intervals are shown.")