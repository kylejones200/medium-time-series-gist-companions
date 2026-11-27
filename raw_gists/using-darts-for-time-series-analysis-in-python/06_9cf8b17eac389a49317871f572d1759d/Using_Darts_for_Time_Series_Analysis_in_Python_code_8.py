import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datetime import datetime
from darts import TimeSeries
from darts.dataprocessing.transformers import MissingValuesFiller, Scaler
from darts.metrics import mae
from darts.models import NBEATSModel, FFT
from darts.utils.callbacks import TFMProgressBar
from pandas_datareader.data import DataReader

warnings.filterwarnings("ignore")
import logging
logging.disable(logging.CRITICAL)

def fetch_fred_data(series_id, start_date='2000-01-01', end_date=None, save_csv=False):
    """
    Fetch data from FRED using pandas_datareader.
    
    Args:
        series_id (str): The FRED series ID.
        start_date (str): The start date for data retrieval.
        end_date (str): The end date (defaults to today).
        save_csv (bool): Whether to save the data to a CSV file.
    
    Returns:
        pandas.DataFrame: Processed time series data.
    """
    if end_date is None:
        end_date = datetime.now().strftime('%Y-%m-%d')

    df = DataReader(series_id, 'fred', start=start_date, end=end_date)
    df = df.rename(columns={series_id: 'value'})
    df = df.dropna()
    df = df.sort_index()
    
    if save_csv:
        csv_filename = f"{series_id}_data.csv"
        df.to_csv(csv_filename)
        print(f"Data saved to {csv_filename}")
    
    return df

def generate_torch_kwargs():
    return {
        "pl_trainer_kwargs": {
            "accelerator": "cpu",
            "callbacks": [TFMProgressBar(enable_train_bar_only=True)],
        }
    }

def plot_forecast(train, val, pred, title):
    plt.figure(figsize=(12, 6))
    train.plot(label="Train")
    val.plot(label="Validation")
    pred.plot(label="Prediction")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Spread")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{title.replace(' ', '_')}.png")
    plt.show()
    print(f"MAE: {mae(pred, val):.4f}")

if __name__ == "__main__":
    series_id = "T10Y2Y"
    
    # Fetch data from FRED using DataReader
    df = fetch_fred_data(series_id)
    print("Data fetched successfully.")
    
    # Resample to daily frequency with forward fill
    df = df.resample('D').ffill()
    
    # Create TimeSeries and fill missing values
    series = TimeSeries.from_dataframe(df, value_cols=["value"], freq='D')
    filler = MissingValuesFiller()
    scaler = Scaler()
    series = filler.transform(series).astype(np.float32)
    
    # Split into train and validation sets
    train, val = series.split_after(pd.Timestamp("2020-01-01"))
    train_scaled = scaler.fit_transform(train)
    val_scaled = scaler.transform(val)
    
    # N-BEATS model
    model_nbeats = NBEATSModel(
        input_chunk_length=30,
        output_chunk_length=7,
        generic_architecture=True,
        num_stacks=10,
        num_blocks=1,
        num_layers=4,
        layer_widths=512,
        n_epochs=100,
        nr_epochs_val_period=1,
        batch_size=800,
        random_state=42,
        model_name="nbeats_run",
        save_checkpoints=True,
        force_reset=True,
        **generate_torch_kwargs(),
    )
    model_nbeats.fit(train_scaled, val_series=val_scaled)
    nbeats_pred = model_nbeats.predict(len(val_scaled))
    nbeats_pred = scaler.inverse_transform(nbeats_pred)
    plot_forecast(train, val, nbeats_pred, "NBEATS Forecast")
    
    # FFT model (basic)
    model_fft = FFT(required_matches=set(), nr_freqs_to_keep=None)
    model_fft.fit(train)
    fft_pred = model_fft.predict(len(val))
    plot_forecast(train, val, fft_pred, "Basic FFT Forecast")
    
    # FFT with all frequencies
    model_fft_all = FFT(nr_freqs_to_keep=None)
    model_fft_all.fit(train)
    fft_all_pred = model_fft_all.predict(len(val))
    plot_forecast(train, val, fft_all_pred, "FFT Forecast (All Frequencies)")
    
    # FFT with limited frequencies
    model_fft_limited = FFT(nr_freqs_to_keep=20)
    model_fft_limited.fit(train)
    fft_limited_pred = model_fft_limited.predict(len(val))
    plot_forecast(train, val, fft_limited_pred, "FFT Forecast (Limited Frequencies)")
    
    # FFT with polynomial trend
    model_fft_trend = FFT(trend="poly")
    model_fft_trend.fit(train)
    fft_trend_pred = model_fft_trend.predict(len(val))
    plot_forecast(train, val, fft_trend_pred, "FFT Forecast with Polynomial Trend")
    
    print("Forecasting completed and visualizations saved.")
