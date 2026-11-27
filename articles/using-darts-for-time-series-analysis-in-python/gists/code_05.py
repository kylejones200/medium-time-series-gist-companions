from darts.metrics import mae, rmse, mape
# Evaluate the model
print("MAE: ", mae(val, forecast))
print("RMSE: ", rmse(val, forecast) 
print("MAPE: ", mape(val, forecast))