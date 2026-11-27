from darts.models import EnsembleModel 
ensemble = EnsembleModel([ExponentialSmoothing(), ARIMA()]) 
ensemble.fit(series) 
forecast = ensemble.predict(10)