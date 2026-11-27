# Compute a 3-day rolling standard deviation
df["rolling_std"] = df["value"].rolling(window=3).std()
df.head()