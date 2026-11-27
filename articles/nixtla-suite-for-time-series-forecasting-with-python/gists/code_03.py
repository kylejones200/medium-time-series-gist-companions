import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlforecast import MLForecast
from lightgbm import LGBMRegressor
# Assuming df is your FRED data DataFrame
# If it's not already in the correct format, you might need to preprocess it
df = df.rename(columns={'date': 'ds', 'value': 'y'})
df['unique_id'] = 'GDPC1'  # Add a unique identifier for the series
# Initialize the MLForecast model
model = MLForecast(
    models=[LGBMRegressor()],
    freq='Q',  # Change to quarterly frequency for GDP data
    lags=[1, 2, 4],  # Adjust lags for quarterly data
    date_features=['quarter', 'year']
)
# Fit the model
model.fit(df)
# Generate forecasts
horizon = 4  # Forecast next 4 quarters
forecasts = model.predict(horizon)
print("Forecasts:")
print(forecasts.head())
print("\nForecast columns:")
print(forecasts.columns)
# Prepare data for visualization
historical_data = df
forecast_data = forecasts
# Visualize the results
plt.figure(figsize=(12, 6))
plt.plot(historical_data['ds'], historical_data['y'], label='Historical Data')
plt.plot(forecast_data['ds'], forecast_data['LGBMRegressor'], label='Forecast', color='red')
plt.title('GDP Forecast with MLForecast (LGBMRegressor)')
plt.xlabel('Date')
plt.ylabel('GDP')
plt.legend()
plt.show()
# Calculate and print forecast metrics
actual_values = historical_data.iloc[-horizon:]
forecast_values = forecast_data['LGBMRegressor']
mse = np.mean((actual_values['y'].values - forecast_values.values) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(actual_values['y'].values - forecast_values.values))
print(f"\nForecast Metrics:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")