"""
Creating Dates and Times
"""
import arrow
# Get the current time
now = arrow.now()
print(now)
# Create a specific date and time
specific = arrow.get(2024, 12, 20, 15, 30)
print(specific)
# Parse a date string
parsed = arrow.get("2023-12-20T15:30:00", "YYYY-MM-DDTHH:mm:ss")
print(parsed)