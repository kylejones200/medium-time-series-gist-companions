# Multivariate feature extraction
# Add another variable to the dataset
time_series["value2"] = time_series["value"] * 0.5 + np.random.normal(0, 0.05, len(time_series))
# Extract features from both variables
features_multivariate = extract_features(
    time_series, 
    column_id="id", 
    column_sort="time", 
    default_fc_parameters=EfficientFCParameters(),
    n_jobs=0
)
print("\nMultivariate features:")
print(features_multivariate.head())