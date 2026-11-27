# Fill missing values with the mean of the column
df["mean_fill"] = df["value"].fillna(df["value"].mean())
df.head()