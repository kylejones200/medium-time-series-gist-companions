"""
Handling Intervals. Example: Calculate Duration
"""
start = arrow.get("2024-12-20 10:00:00", "YYYY-MM-DD HH:mm:ss")
end = arrow.get("2024-12-20 15:00:00", "YYYY-MM-DD HH:mm:ss")
# Duration in seconds
duration = (end - start).seconds
print(f"Duration: {duration} seconds")