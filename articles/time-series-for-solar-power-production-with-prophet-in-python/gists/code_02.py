from prophet import Prophet
df.columns = ["ds", "y"]
df.dropna(inplace= True)
m = Prophet()
m.fit(df)
future = m.make_future_dataframe(periods=365*2)
fcst = m.predict(future)
fig = m.plot(fcst)
forecast = m.predict(future)