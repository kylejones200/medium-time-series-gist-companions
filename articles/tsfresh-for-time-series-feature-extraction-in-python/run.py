"""Assembled companion for: TSFresh for Time Series Feature Extraction in Python
https://medium.com/@kyle-t-jones/tsfresh-for-time-series-feature-extraction-in-python-c4ee791f467c

Synthetic multi-series panel + MinimalFCParameters feature extraction and a
small RandomForest classifier, matching the Gist workflow without notebook cells.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from tsfresh import extract_features, select_features
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.feature_extraction import MinimalFCParameters

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    n_series, n_time = 30, 50
    rows = []
    target = {}
    for i in range(n_series):
        t = np.arange(n_time)
        freq = 1 + (i % 2)
        val = np.sin(2 * np.pi * freq * t / n_time) + rng.normal(0, 0.1, n_time)
        rows.append(pd.DataFrame({"id": i, "time": t, "value": val}))
        target[i] = i % 2
    time_series = pd.concat(rows, ignore_index=True)
    features = extract_features(
        time_series, column_id="id", column_sort="time",
        default_fc_parameters=MinimalFCParameters(), n_jobs=0, disable_progressbar=True,
    )
    features = impute(features)
    y = pd.Series(target)
    selected = select_features(features, y)
    if selected.empty:
        selected = features
    X_train, X_test, y_train, y_test = train_test_split(selected, y, test_size=0.3, random_state=42)
    clf = RandomForestClassifier(n_estimators=50, random_state=42)
    clf.fit(X_train, y_train)
    acc = accuracy_score(y_test, clf.predict(X_test))
    logger.info("Holdout accuracy: %.3f", acc)
    pd.Series({"accuracy": acc, "n_features": selected.shape[1]}).to_csv(out / "tsfresh_metrics.csv")
    print({"accuracy": acc, "n_features": int(selected.shape[1])})

if __name__ == "__main__":
    main()
