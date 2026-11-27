"""Assembled companion for: Time series for solar power production with Prophet in Python
https://medium.com/@kyle-t-jones/time-series-for-solar-power-production-with-prophet-9c0c0fac537b

Original Gists read data/power.csv. This companion synthesizes a daily solar-like
series so the Prophet workflow runs without a private CSV.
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
    data = Path("data"); data.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    ds = pd.date_range("2018-01-01", periods=800, freq="D")
    y = 5 + 3 * np.sin(2 * np.pi * np.arange(len(ds)) / 365) + rng.normal(0, 0.4, len(ds))
    y = np.clip(y, 0, None)
    df = pd.DataFrame({"ds": ds, "y": y})
    df.to_csv(data / "power.csv", index=False)
    m = Prophet(daily_seasonality=False, yearly_seasonality=True)
    m.fit(df)
    future = m.make_future_dataframe(periods=90)
    fcst = m.predict(future)
    fig = m.plot(fcst)
    fig.savefig(out / "solar_prophet.png", dpi=120); plt.close(fig)
    fcst.tail(90).to_csv(out / "solar_forecast.csv", index=False)
    logger.info("Forecast horizon rows: %d", 90)

if __name__ == "__main__":
    main()
