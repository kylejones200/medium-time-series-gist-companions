# Multivariate forecasting
# Add a secondary variable (e.g., external temperature)
temperature = 20 + 2 * np.sin(2 * np.pi * np.arange(100) / 30) + np.random.normal(scale=1, size=100)
df["Temperature"] = temperature
# Create a multivariate TimeSeries
multivariate_series = TimeSeries.from_dataframe(df, time_col="Date", value_cols=["Value", "Temperature"])
# Split the multivariate data into train and test sets
multivariate_train, multivariate_test = multivariate_series.split_before(0.8)
# Initialize and train the N-BEATS model for multivariate data
multivariate_model = NBEATSModel(input_chunk_length=30, output_chunk_length=10, n_epochs=50, random_state=42)
multivariate_model.fit(multivariate_train)
# Perform backtesting on multivariate data
multivariate_backtest_results = multivariate_model.backtest(
    multivariate_series,
    start=0.8,
    forecast_horizon=10,
    stride=1,
    retrain=False,
    verbose=True,
    metric=[mape, rmse, mae],
)
# Print the multivariate backtest results
print("\nMultivariate Backtest Results:")
print(f"MAPE: {multivariate_backtest_results[0]:.2f}%")
print(f"RMSE: {multivariate_backtest_results[1]:.2f}")
print(f"MAE: {multivariate_backtest_results[2]:.2f}")
# Generate historical forecasts for multivariate data
multivariate_historical_forecasts = multivariate_model.historical_forecasts(
    multivariate_series,
    start=0.8,
    forecast_horizon=10,
    stride=1,
    retrain=False,
    verbose=True,
)
# Plot results for the primary series in multivariate forecast
plt.figure(figsize=(12, 6))
multivariate_series["Value"].plot(label="Actual")
multivariate_historical_forecasts["Value"].plot(label="Forecast")
plt.title("N-BEATS Multivariate - Historical Forecasts (Primary Series)")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.savefig("NBEATS_Multivariate_Backtest.png")
plt.show()