# Create a target variable (classify based on frequency)
target = pd.Series(index=range(n_series), dtype=int)
target[features_imputed.index % 2 == 0] = 0  # Even indices
target[features_imputed.index % 2 == 1] = 1  # Odd indices
# Select relevant features
selected_features = select_features(features_imputed, target)
# If no features were selected, use all features
if selected_features.empty:
    print("\nNo features were selected. Using all features.")
    selected_features = features_imputed
else:
    print("\nSelected features:")
    print(selected_features.head())
print(f"\nNumber of features: {selected_features.shape[1]}")
print("\nNames of features (first 10):")
print(selected_features.columns.tolist()[:10])