# Convert to a different time zone
df["converted"] = df["arrow_timestamp"].apply(lambda x: x.to("America/New_York"))
print(df)