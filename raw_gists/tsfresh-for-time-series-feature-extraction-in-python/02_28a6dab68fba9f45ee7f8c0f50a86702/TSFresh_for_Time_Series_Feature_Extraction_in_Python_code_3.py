# Extract features
features = extract_features(time_series, column_id="id", column_sort="time", n_jobs=0)
print("\nExtracted features:")
print(features.head())
# Impute NaN values
features_imputed = impute(features)