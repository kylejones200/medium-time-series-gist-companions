# Visualize some of the time series
plt.figure(figsize=(12, 6))
for i in range(5):  # Plot first 5 time series
    plt.plot(time_series[time_series['id'] == i]['time'], 
             time_series[time_series['id'] == i]['value'], 
             label=f'Series {i}')
plt.title('Sample of Time Series')
plt.xlabel('Time')
plt.ylabel('Value')
plt.legend()
plt.savefig("sample_TS.png")
plt.show()