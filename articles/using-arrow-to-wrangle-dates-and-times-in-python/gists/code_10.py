"""
Arrow and Pandas
Example: Converting Timestamps in a DataFrame
"""
import pandas as pd
# Sample data
data = {"timestamp": ["2023-12-20 15:30:00", "2023-12-21 16:00:00"]}
df = pd.DataFrame(data)
# Convert to Arrow objects
df["arrow_timestamp"] = df["timestamp"].apply(lambda x: arrow.get(x))
print(df)