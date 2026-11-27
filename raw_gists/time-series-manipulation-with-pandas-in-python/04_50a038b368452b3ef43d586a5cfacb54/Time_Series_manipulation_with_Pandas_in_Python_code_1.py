import pandas as pd
import numpy as np
# Create a simple time series
date_range = pd.date_range(start="2023-01-01", periods=10, freq="D")
data = {"value": np.arange(10)}
df = pd.DataFrame(data, index=date_range)
# Shift data by one day to create a lagged feature
df["lagged_value"] = df["value"].shift(1)
df.head()