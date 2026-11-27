"""
Rounding and Flooring
"""
# Round to the nearest hour
rounded = now.ceil("hour")
print(rounded)
# Floor to the start of the day
floored = now.floor("day")
print(floored)