# Simulate missing data
df.loc["2023-01-05", "value"] = np.nan
# Fill missing values with the last available value
df["forward_fill"] = df["value"].fillna(method="ffill")
df.head()