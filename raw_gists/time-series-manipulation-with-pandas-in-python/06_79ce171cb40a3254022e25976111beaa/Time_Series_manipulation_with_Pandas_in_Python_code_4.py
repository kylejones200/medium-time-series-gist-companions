# Downsampling
# Resample daily data to weekly sums
weekly = df.resample("W").sum()
weekly.head()
# Upsampling 
# Resample weekly data to daily, filling missing values with interpolation
upsampled = weekly.resample("D").interpolate("linear")
upsampled.head()