start = datetime.datetime(2010, 1, 1)
end = datetime.datetime(2024, 10, 20)
df = web.DataReader('unrate', 'fred', start, end)
df.head()