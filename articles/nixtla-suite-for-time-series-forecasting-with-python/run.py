"""Assembled companion for: Nixtla Suite for Time Series Forecasting with Python
https://medium.com/@kyle-t-jones/nixtla-suite-for-time-series-forecasting-with-python-b0f318365e9b

Uses StatsForecast AutoARIMA on synthetic panel data (Gist 2 path). Heavier
MLForecast/LightGBM snippets remain under gists/ for reference.
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

os.environ["NIXTLA_ID_AS_COL"] = "1"
logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2021-01-01", periods=200, freq="D")
    rows = []
    for uid in ("A", "B"):
        y = 20 + np.cumsum(rng.normal(0, 0.5, len(dates)))
        rows.append(pd.DataFrame({"unique_id": uid, "ds": dates, "y": y}))
    df = pd.concat(rows, ignore_index=True)
    sf = StatsForecast(models=[AutoARIMA(season_length=7)], freq="D", n_jobs=1)
    sf.fit(df)
    fcst = sf.predict(h=14)
    fcst.to_csv(out / "nixtla_forecast.csv", index=False)
    plot_df = df[df.unique_id == "A"].tail(60)
    pred = fcst[fcst.unique_id == "A"]
    plt.figure(figsize=(10, 4))
    plt.plot(plot_df.ds, plot_df.y, label="history")
    plt.plot(pred.ds, pred["AutoARIMA"], label="forecast")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "nixtla_forecast.png", dpi=120); plt.close()
    logger.info("Wrote forecast for %d series", df.unique_id.nunique())
    print(fcst.head())

if __name__ == "__main__":
    main()
