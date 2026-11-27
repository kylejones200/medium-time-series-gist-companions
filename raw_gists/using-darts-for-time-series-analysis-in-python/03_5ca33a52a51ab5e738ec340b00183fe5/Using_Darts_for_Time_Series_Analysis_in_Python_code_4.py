from darts.models import NBEATSModel
# Fit an N-BEATS model
model = NBEATSModel(input_chunk_length=12, output_chunk_length=6, n_epochs=50)
model.fit(train)
forecast = model.predict(len(val))
# Plot the results
series.plot(label="Actual")
forecast.plot(label="Forecast")