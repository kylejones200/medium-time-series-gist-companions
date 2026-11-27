"""
Manipulating Dates and Times. Example: adding or subtracting time.
"""
# Add time
future = now.shift(days=7, hours=5)
print(future)
# Subtract time
past = now.shift(months=-1)
print(past)