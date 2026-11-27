# Combine techniques: Shift, resample, and fill missing values
df["weekly_sum"] = df["value"].resample("W").sum()
df["weekly_sum_shifted"] = df["weekly_sum"].shift(1).fillna(0)
df["weekly_avg"] = df["weekly_sum"].rolling(window=2).mean()
df.tail()