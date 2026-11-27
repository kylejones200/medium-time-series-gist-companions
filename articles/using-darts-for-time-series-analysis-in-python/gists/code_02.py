from darts.models import ExponentialSmoothing
# Fit the model and predict the next 10 steps
model = ExponentialSmoothing()
model.fit(series)
forecast = model.predict(10)
# Plot the results using matplotlib
plt.figure(figsize=(10, 6))
series.plot(label="Actual")
forecast.plot(label="Forecast")
plt.title("Exponential Smoothing Forecast")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.savefig("ExponentialSmoothing.png")
plt.tight_layout()
plt.show()