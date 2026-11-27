# Compute a 3-day rolling mean
df["rolling_mean"] = df["value"].rolling(window=3).mean()
df.head()