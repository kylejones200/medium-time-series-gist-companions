"""Assembled companion for: N-BEATS for Time Series Forecasting in Python
https://medium.com/@kyle-t-jones/n-beats-for-time-series-forecasting-in-python-b4a61858fe49

Gists used NBEATS via darts on synthetic data. This runnable version keeps the
same flow with a tiny epoch count so it finishes quickly.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
# Import torch before matplotlib/darts so darts detects the torch backend.
import torch  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import NBEATSModel
from darts.metrics import mape, rmse, mae

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    values = 10 + np.sin(np.arange(120) / 7) + rng.normal(0, 0.3, 120)
    df = pd.DataFrame({"Date": dates, "Value": values})
    series = TimeSeries.from_dataframe(df, time_col="Date", value_cols="Value")
    train, test = series.split_before(0.8)
    # Force CPU + float32: Apple MPS rejects float64 model casts from darts.
    model = NBEATSModel(
        input_chunk_length=14,
        output_chunk_length=7,
        n_epochs=5,
        random_state=42,
        pl_trainer_kwargs={"accelerator": "cpu", "devices": 1},
    )
    model.fit(train.astype("float32"), verbose=False)
    forecast = model.predict(len(test))
    metrics = {
        "mae": float(mae(test, forecast)),
        "rmse": float(rmse(test, forecast)),
        "mape": float(mape(test, forecast)),
    }
    logger.info("Metrics: %s", metrics)
    plt.figure(figsize=(10, 5))
    train.plot(label="train")
    test.plot(label="test")
    forecast.plot(label="forecast")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "nbeats_forecast.png", dpi=120); plt.close()
    pd.Series(metrics).to_csv(out / "nbeats_metrics.csv")
    df["Temperature"] = 20 + 2 * np.sin(2 * np.pi * np.arange(len(df)) / 30) + rng.normal(0, 1, len(df))
    multi = TimeSeries.from_dataframe(df, time_col="Date", value_cols=["Value", "Temperature"])
    logger.info("Multivariate series components: %s", multi.n_components)
    print(metrics)

if __name__ == "__main__":
    main()
