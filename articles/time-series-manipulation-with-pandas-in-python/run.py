"""Assembled Gists for: Time Series manipulation with Pandas in Python
https://medium.com/@kyle-t-jones/time-series-manipulation-with-pandas-in-python-ac8ffc64b670
"""
from __future__ import annotations
from pathlib import Path
import logging
import pandas as pd
import numpy as np
# Create a simple time series
date_range = pd.date_range(start="2023-01-01", periods=10, freq="D")
data = {"value": np.arange(10)}
df = pd.DataFrame(data, index=date_range)
# Shift data by one day to create a lagged feature
df["lagged_value"] = df["value"].shift(1)
df.head()

# Compute a 3-day rolling mean
df["rolling_mean"] = df["value"].rolling(window=3).mean()
df.head()

# Compute a 3-day rolling standard deviation
df["rolling_std"] = df["value"].rolling(window=3).std()
df.head()

# Downsampling
# Resample daily data to weekly sums
weekly = df.resample("W").sum()
weekly.head()
# Upsampling 
# Resample weekly data to daily, filling missing values with interpolation
upsampled = weekly.resample("D").interpolate("linear")
upsampled.head()

# Simulate missing data
df.loc["2023-01-05", "value"] = np.nan
# Fill missing values with the last available value
df["forward_fill"] = df["value"].ffill()
df.head()

# Fill missing values with the mean of the column
df["mean_fill"] = df["value"].fillna(df["value"].mean())
df.head()

# Combine techniques: Shift, resample, and fill missing values
weekly_sum = df["value"].resample("W").sum()
df["weekly_sum"] = weekly_sum.reindex(df.index)
df["weekly_sum_shifted"] = df["weekly_sum"].shift(1).fillna(0)
df["weekly_avg"] = df["weekly_sum"].rolling(window=2).mean()
df.tail()

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    print(df.tail())
    df.to_csv(out / "pandas_ts_result.csv")
    print("Wrote", out / "pandas_ts_result.csv")

if __name__ == "__main__":
    main()
