"""
ARIMA
"""
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import ARIMA
    
# Fit the ARIMA model and predict the next 30 steps with 1000 samples
model = ARIMA(p=1, d=1, q=1)  # Adjust these parameters as needed
model.fit(series)
forecast = model.predict(n=30, num_samples=1000)
    
# Plot the results with uncertainty 
plt.figure(figsize=(12, 6))
series[-365:].plot(label="Actual", color='blue')
forecast.plot(label="Forecast", color='red')
    
plt.title("10-Year Treasury Constant Maturity Minus 2-Year Treasury Constant Maturity")
plt.xlabel("Date")
plt.ylabel("Spread")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("ARIMA_Forecast.png")
plt.show()