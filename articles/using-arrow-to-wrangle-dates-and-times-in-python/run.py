"""Assembled Gists for: Using Arrow to wrangle dates and times in Python
https://medium.com/@kyle-t-jones/using-arrow-to-wrangle-dates-and-times-in-python-05f2e08de508
"""
from __future__ import annotations
from pathlib import Path
import logging
import arrow
import pandas as pd
from pytz import all_timezones

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    """
    Creating Dates and Times
    """
    # Get the current time
    now = arrow.now()
    print(now)
    # Create a specific date and time
    specific = arrow.get(2024, 12, 20, 15, 30)
    print(specific)
    # Parse a date string
    parsed = arrow.get("2023-12-20T15:30:00", "YYYY-MM-DDTHH:mm:ss")
    print(parsed)
    # Convert to a specific time zone
    ny_time = now.to("America/New_York")
    print(ny_time)
    # Convert to UTC
    utc_time = ny_time.to("UTC")
    print(utc_time)
    """
    Manipulating Dates and Times. Example: adding or subtracting time.
    """
    # Add time
    future = now.shift(days=7, hours=5)
    print(future)
    # Subtract time
    past = now.shift(months=-1)
    print(past)
    """
    Rounding and Flooring
    """
    # Round to the nearest hour
    rounded = now.ceil("hour")
    print(rounded)
    # Floor to the start of the day
    floored = now.floor("day")
    print(floored)
    """
    Formatting Dates and Times. Example: Custom Formats
    """
    formatted = now.format("YYYY-MM-DD HH:mm:ss")
    print(formatted)
    # Human-Readable Formats
    # Natural language output
    readable = now.humanize()
    print(readable)  # e.g., "just now"
    # Humanize a specific time
    future_readable = future.humanize()
    print(future_readable)  # e.g., "in 7 days"
    """
    Parsing and Converting Dates
    """
    # Parse a date string with a custom format
    parsed = arrow.get("20-12-2023 15:30", "DD-MM-YYYY HH:mm")
    print(parsed)
    # Format back to a string
    formatted_back = parsed.format("MM/DD/YYYY")
    print(formatted_back)
    """
    Working with Time Zones
    """
    # List all available time zones
    print(all_timezones[:5])  # Display the first five time zones
    # Get the current time in a specific time zone
    tokyo_time = arrow.now("Asia/Tokyo")
    print(tokyo_time)
    """
    Arrow and Pandas
    Example: Converting Timestamps in a DataFrame
    """
    # Sample data
    data = {"timestamp": ["2023-12-20 15:30:00", "2023-12-21 16:00:00"]}
    df = pd.DataFrame(data)
    # Convert to Arrow objects
    df["arrow_timestamp"] = df["timestamp"].apply(lambda x: arrow.get(x))
    print(df)
    # Convert to a different time zone
    df["converted"] = df["arrow_timestamp"].apply(lambda x: x.to("America/New_York"))
    print(df)
    """
    Handling Intervals. Example: Calculate Duration
    """
    start = arrow.get("2024-12-20 10:00:00", "YYYY-MM-DD HH:mm:ss")
    end = arrow.get("2024-12-20 15:00:00", "YYYY-MM-DD HH:mm:ss")
    # Duration in seconds
    duration = (end - start).seconds
    print(f"Duration: {duration} seconds")
    (out / "arrow_ok.txt").write_text(f"duration_seconds={duration}\n")
    print("Wrote", out / "arrow_ok.txt")

if __name__ == '__main__':
    main()
