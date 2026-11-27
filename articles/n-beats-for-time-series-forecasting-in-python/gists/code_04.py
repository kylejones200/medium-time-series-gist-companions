# Plot ACF
plt.figure(figsize=(10, 6))
plot_acf(series, max_lag=50)
plt.title("Autocorrelation Function")
plt.savefig("ACF_plot.png")
plt.show()