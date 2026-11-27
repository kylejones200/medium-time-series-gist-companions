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