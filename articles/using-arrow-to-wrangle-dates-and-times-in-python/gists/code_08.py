"""
Parsing and Converting Dates
"""
# Parse a date string with a custom format
parsed = arrow.get("20-12-2023 15:30", "DD-MM-YYYY HH:mm")
print(parsed)
# Format back to a string
formatted_back = parsed.format("MM/DD/YYYY")
print(formatted_back)