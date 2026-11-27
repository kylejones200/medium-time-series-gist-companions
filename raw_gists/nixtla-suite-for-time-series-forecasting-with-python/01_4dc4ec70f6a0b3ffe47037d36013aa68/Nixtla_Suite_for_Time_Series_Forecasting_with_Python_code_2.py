import os
import pandas as pd
import numpy as np
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA
import matplotlib.pyplot as plt
# Set the environment variable to adopt the new behavior
os.environ['NIXTLA_ID_AS_COL'] = '1'
# Create a sample time series dataset
np.random.seed(42)
dates = pd.date_range(start='2021-01-01', end='2022-12-31', freq='D')
values = np.cumsum(np.random.randn(len(dates))) + 100  # Random walk
df = pd.DataFrame({
    'unique_id': 'series1',
    'ds': dates,
    'y': values
})
# Initialize the StatsForecast model
models = [AutoARIMA(season_length=7)]
sf = StatsForecast(models=models, freq='D', n_jobs=-1)
# Fit the model and generate forecasts
horizon = 14
forecasts = sf.forecast(df=df, h=horizon)
print("Forecasts:")
print(forecasts.head())
# Visualize the results
plt.figure(figsize=(12, 6))
plt.plot(df['ds'], df['y'], label='Historical Data')
# Check if 'unique_id' is in the columns (new behavior)
if 'unique_id' in forecasts.columns:
    forecasts = forecasts[forecasts['unique_id'] == 'series1']
plt.plot(forecasts['ds'], forecasts['AutoARIMA'], label='Forecast', color='red')
plt.title('Time Series Forecast with AutoARIMA')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.savefig("AutoARIMA.png")
plt.show()
# Calculate and print forecast metrics
actual_values = df.iloc[-horizon:]
forecast_values = forecasts['AutoARIMA']
mse = np.mean((actual_values['y'].values - forecast_values.values) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(actual_values['y'].values - forecast_values.values))
print(f"\nForecast Metrics:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")