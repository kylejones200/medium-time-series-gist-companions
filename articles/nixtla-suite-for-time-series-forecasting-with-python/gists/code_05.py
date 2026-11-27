import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
# Prepare features
df['date_ordinal'] = pd.to_datetime(df['ds']).map(lambda x: x.toordinal())
# Split the data
train, test = train_test_split(df, test_size=0.2, shuffle=False)
# Prepare X and y for the model
X_train = train[['date_ordinal']]
y_train = train['y']
X_test = test[['date_ordinal']]
y_test = test['y']
# Train the model
model = LinearRegression()
model.fit(X_train, y_train)
# Make predictions
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)
# Prepare data for future predictions
future_dates = pd.date_range(start=df['ds'].max() + pd.Timedelta(days=1), periods=14, freq='D')
future_df = pd.DataFrame({'ds': future_dates})
future_df['date_ordinal'] = pd.to_datetime(future_df['ds']).map(lambda x: x.toordinal())
future_pred = model.predict(future_df[['date_ordinal']])
# Visualize the results
plt.figure(figsize=(12, 6))
plt.plot(train['ds'], train['y'], label='Training Data')
plt.plot(test['ds'], test['y'], label='Test Data')
plt.plot(train['ds'], train_pred, label='Training Predictions', linestyle='--')
plt.plot(test['ds'], test_pred, label='Test Predictions', linestyle='--')
plt.plot(future_df['ds'], future_pred, label='Future Predictions', linestyle='--', color='red')
plt.title('Time Series Forecast')
plt.xlabel('Date')
plt.ylabel('Value')
plt.legend()
plt.show()
# Calculate and print forecast metrics
mse = np.mean((y_test - test_pred) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(y_test - test_pred))
print(f"\nForecast Metrics:")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")