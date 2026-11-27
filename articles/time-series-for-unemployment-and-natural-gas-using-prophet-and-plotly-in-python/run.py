"""Assembled companion for: Time series for unemployment and natural gas using Prophet and Plotly in Python
https://medium.com/@kyle-t-jones/time-series-for-unemployment-and-natural-gas-using-prophet-and-plotly-cc0fb7417a1f

Original Gists pulled FRED UNRATE via pandas_datareader. This companion uses a
synthetic unemployment-like monthly series so the example runs offline.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    ds = pd.date_range("2010-01-01", "2024-10-01", freq="MS")
    y = 5.5 + 1.5 * np.sin(np.arange(len(ds)) / 18) + np.cumsum(rng.normal(0, 0.05, len(ds)))
    df = pd.DataFrame({"ds": ds, "y": y})
    m = Prophet(yearly_seasonality=True)
    m.fit(df)
    future = m.make_future_dataframe(periods=12, freq="MS")
    fcst = m.predict(future)
    fig = m.plot(fcst)
    fig.savefig(out / "unemployment_prophet.png", dpi=120); plt.close(fig)
    fcst.tail(12).to_csv(out / "unemployment_forecast.csv", index=False)
    logger.info("Wrote 12-month unemployment-style forecast")

if __name__ == "__main__":
    main()
