import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlforecast import MLForecast
from lightgbm import LGBMRegressor
# Create sample data
np.random.seed(42)
dates = pd.date_range(start='2021-01-01', end='2022-12-31', freq='D')
values = np.cumsum(np.random.randn(len(dates))) + 100  # Random walk
df = pd.DataFrame({
    'unique_id': 'series1',
    'ds': dates,
    'y': values
})
# Initialize the MLForecast model
model = MLForecast(
    models=[LGBMRegressor()],
    freq='D',
    lags=[1, 7, 14],
    date_features=['dayofweek', 'day']
)
# Fit the model
model.fit(df)
# Generate forecasts
horizon = 14
forecasts = model.predict(horizon)
print("Forecasts:")
print(forecasts.head())
print("\nForecast columns:")
print(forecasts.columns)
# Prepare data for visualization
historical_data = df[df['unique_id'] == 'series1']
forecast_data = forecasts[forecasts['unique_id'] == 'series1']
# Use the correct column name for predictions
prediction_col = 'LGBMRegressor'
# Visualize the results
plt.figure(figsize=(12, 6))
plt.plot(historical_data['ds'], historical_data['y'], label='Historical Data')
plt.plot(forecast_data['ds'], forecast_data[prediction_col], label='Forecast', color='red')
plt.title('Time Series Forecast with MLForecast (LGBMRegressor)')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.show()
# Calculate and print forecast metrics
actual_values = historical_data.iloc[-horizon:]
forecast_values = forecast_data[prediction_col]
mse = np.mean((actual_values['y'].values - forecast_values.values) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(actual_values['y'].values - forecast_values.values))
print(f"\nForecast Metrics:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")