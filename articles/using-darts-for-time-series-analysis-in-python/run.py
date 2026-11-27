"""Assembled companion for: Using Darts for Time Series Analysis in Python
https://medium.com/@kyle-t-jones/using-darts-for-time-series-analysis-in-python-dc92e08c43e5

Original Gists mixed FRED downloads, ExponentialSmoothing, ARIMA, N-BEATS, and
ensemble snippets. This runnable path uses synthetic data + ExponentialSmoothing
and ARIMA so the companion stays offline and fast. Full Gist sources are under gists/.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import ExponentialSmoothing, ARIMA
from darts.metrics import mae, rmse, mape

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-01", periods=120, freq="MS")
    values = 100 + np.cumsum(rng.normal(0.2, 1.0, len(dates)))
    series = TimeSeries.from_times_and_values(dates, values)
    train, val = series.split_before(0.8)

    model = ExponentialSmoothing()
    model.fit(train)
    forecast = model.predict(len(val))
    metrics = {
        "mae": float(mae(val, forecast)),
        "rmse": float(rmse(val, forecast)),
        "mape": float(mape(val, forecast)),
    }
    logger.info("ExpSmoothing metrics: %s", metrics)

    arima = ARIMA(p=1, d=1, q=1)
    arima.fit(train)
    arima_fc = arima.predict(len(val))
    logger.info("ARIMA MAE: %.3f", float(mae(val, arima_fc)))

    plt.figure(figsize=(10, 5))
    train.plot(label="train"); val.plot(label="val"); forecast.plot(label="exp_smooth")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "darts_forecast.png", dpi=120); plt.close()
    pd.Series(metrics).to_csv(out / "darts_metrics.csv")
    print(metrics)

if __name__ == "__main__":
    main()
