"""
Working with Time Zones
"""
# List all available time zones
from pytz import all_timezones
print(all_timezones[:5])  # Display the first five time zones
# Get the current time in a specific time zone
tokyo_time = arrow.now("Asia/Tokyo")
print(tokyo_time)