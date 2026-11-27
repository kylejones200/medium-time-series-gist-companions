import pandas as pd
import matplotlib.pyplot as plt
from pandas_datareader.data import DataReader
from datetime import datetime
from darts import TimeSeries
from darts.models import ExponentialSmoothing

def fetch_fred_data(series_id, start_date='2000-01-01', end_date=None):
    """
    Fetch FRED data using pandas_datareader.

    Args:
        series_id (str): FRED series ID.
        start_date (str): Start date for data.
        end_date (str): End date for data. Defaults to today.

    Returns:
        pandas.DataFrame: DataFrame with 'date' as index and 'value' column.
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')
    
    df = DataReader(series_id, 'fred', start=start_date, end=end_date)
    df = df.rename(columns={series_id: 'value'})
    df = df.dropna()
    df = df.resample('D').ffill()  # enforce daily frequency
    df = df.reset_index()
    return df

if __name__ == "__main__":
    # Fetch and resample data
    df = fetch_fred_data('T10Y2Y')

    # Create TimeSeries with enforced frequency
    series = TimeSeries.from_dataframe(df, 'DATE', 'value', freq='D')

    # Fit and forecast
    model = ExponentialSmoothing()
    model.fit(series)
    forecast = model.predict(10)

    # Plot
    plt.figure(figsize=(12, 6))
    series.plot(label="Actual", color='blue')
    forecast.plot(label="Forecast", color='red')
    plt.title("10Y Minus 2Y Treasury Spread Forecast")
    plt.xlabel("Date")
    plt.ylabel("Spread (%)")
    plt.legend()
    plt.grid(False)
    plt.tight_layout()
    plt.savefig("ExponentialSmoothing.png")
    plt.show()
