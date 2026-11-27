# Convert to a specific time zone
ny_time = now.to("America/New_York")
print(ny_time)
# Convert to UTC
utc_time = ny_time.to("UTC")
print(utc_time)