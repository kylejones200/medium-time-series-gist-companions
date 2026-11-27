"""Build cleaned article companions from fetched gists."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "raw_gists"
ART = ROOT / "articles"
ART.mkdir(exist_ok=True)
articles = json.loads((ROOT / "articles.json").read_text())


def code_num(path: Path) -> int:
    m = re.search(r"code_(\d+)", path.name)
    return int(m.group(1)) if m else 999


def clean_snippet(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.strip().startswith("%"):
            continue
        if line.strip().startswith("!"):
            continue
        if line.strip() == 'print("RMSE: ", rmse(val, forecast)':
            line = 'print("RMSE: ", rmse(val, forecast))'
        if 'fillna(method="ffill")' in line:
            line = line.replace('fillna(method="ffill")', "ffill()")
        if "fillna(method='ffill')" in line:
            line = line.replace("fillna(method='ffill')", "ffill()")
        if "from darts.models import Model" in line:
            line = "# " + line + "  # not available in current darts; skip reload demo"
        if "model = Model.load" in line:
            line = "# " + line
        lines.append(line)
    return "\n".join(lines)


def collect_py(slug: str) -> list[Path]:
    adir = RAW / slug
    files: list[Path] = []
    for sub in adir.iterdir():
        if sub.is_dir():
            files.extend(sub.glob("*.py"))
    return sorted(files, key=code_num)


def write_pandas(title: str, url: str, files: list[Path]) -> str:
    body = "\n\n".join(clean_snippet(f.read_text()) for f in files)
    return f'''"""Assembled Gists for: {title}
{url}
"""
from __future__ import annotations
from pathlib import Path
import logging
{body}

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    print(df.tail())
    df.to_csv(out / "pandas_ts_result.csv")
    print("Wrote", out / "pandas_ts_result.csv")

if __name__ == "__main__":
    main()
'''


def write_arrow(title: str, url: str, files: list[Path]) -> str:
    parts = []
    for f in files:
        lines = []
        for line in clean_snippet(f.read_text()).splitlines():
            if line.startswith("import arrow"):
                continue
            if line.startswith("import pandas"):
                continue
            if line.startswith("from pytz"):
                continue
            lines.append(line)
        parts.append("\n".join(lines))
    run = f'''"""Assembled Gists for: {title}
{url}
"""
from __future__ import annotations
import logging
import arrow
import pandas as pd
from pytz import all_timezones

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
'''
    for p in parts:
        for line in p.splitlines():
            run += ("    " + line if line.strip() else "") + "\n"
    run += "\nif __name__ == '__main__':\n    main()\n"
    return run


def write_nbeats(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

Gists used NBEATS via darts on synthetic data. This runnable version keeps the
same flow with a tiny epoch count so it finishes quickly.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import torch  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import NBEATSModel
from darts.metrics import mape, rmse, mae

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2020-01-01", periods=120, freq="D")
    values = 10 + np.sin(np.arange(120) / 7) + rng.normal(0, 0.3, 120)
    df = pd.DataFrame({{"Date": dates, "Value": values}})
    series = TimeSeries.from_dataframe(df, time_col="Date", value_cols="Value")
    train, test = series.split_before(0.8)
    model = NBEATSModel(
        input_chunk_length=14,
        output_chunk_length=7,
        n_epochs=5,
        random_state=42,
        pl_trainer_kwargs={{"accelerator": "cpu", "devices": 1}},
    )
    model.fit(train.astype("float32"), verbose=False)
    forecast = model.predict(len(test))
    metrics = {{
        "mae": float(mae(test, forecast)),
        "rmse": float(rmse(test, forecast)),
        "mape": float(mape(test, forecast)),
    }}
    logger.info("Metrics: %s", metrics)
    plt.figure(figsize=(10, 5))
    train.plot(label="train")
    test.plot(label="test")
    forecast.plot(label="forecast")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "nbeats_forecast.png", dpi=120); plt.close()
    pd.Series(metrics).to_csv(out / "nbeats_metrics.csv")
    df["Temperature"] = 20 + 2 * np.sin(2 * np.pi * np.arange(len(df)) / 30) + rng.normal(0, 1, len(df))
    multi = TimeSeries.from_dataframe(df, time_col="Date", value_cols=["Value", "Temperature"])
    logger.info("Multivariate series components: %s", multi.n_components)
    print(metrics)

if __name__ == "__main__":
    main()
'''


def write_nixtla(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

Uses StatsForecast AutoARIMA on synthetic panel data (Gist 2 path). Heavier
MLForecast/LightGBM snippets remain under gists/ for reference.
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA

os.environ["NIXTLA_ID_AS_COL"] = "1"
logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    dates = pd.date_range("2021-01-01", periods=200, freq="D")
    rows = []
    for uid in ("A", "B"):
        y = 20 + np.cumsum(rng.normal(0, 0.5, len(dates)))
        rows.append(pd.DataFrame({{"unique_id": uid, "ds": dates, "y": y}}))
    df = pd.concat(rows, ignore_index=True)
    sf = StatsForecast(models=[AutoARIMA(season_length=7)], freq="D", n_jobs=1)
    sf.fit(df)
    fcst = sf.predict(h=14)
    fcst.to_csv(out / "nixtla_forecast.csv", index=False)
    plot_df = df[df.unique_id == "A"].tail(60)
    pred = fcst[fcst.unique_id == "A"]
    plt.figure(figsize=(10, 4))
    plt.plot(plot_df.ds, plot_df.y, label="history")
    plt.plot(pred.ds, pred["AutoARIMA"], label="forecast")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "nixtla_forecast.png", dpi=120); plt.close()
    logger.info("Wrote forecast for %d series", df.unique_id.nunique())
    print(fcst.head())

if __name__ == "__main__":
    main()
'''


def write_prophet_solar(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

Original Gists read data/power.csv. This companion synthesizes a daily solar-like
series so the Prophet workflow runs without a private CSV.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    data = Path("data"); data.mkdir(exist_ok=True)
    rng = np.random.default_rng(42)
    ds = pd.date_range("2018-01-01", periods=800, freq="D")
    y = 5 + 3 * np.sin(2 * np.pi * np.arange(len(ds)) / 365) + rng.normal(0, 0.4, len(ds))
    y = np.clip(y, 0, None)
    df = pd.DataFrame({{"ds": ds, "y": y}})
    df.to_csv(data / "power.csv", index=False)
    m = Prophet(daily_seasonality=False, yearly_seasonality=True)
    m.fit(df)
    future = m.make_future_dataframe(periods=90)
    fcst = m.predict(future)
    fig = m.plot(fcst)
    fig.savefig(out / "solar_prophet.png", dpi=120); plt.close(fig)
    fcst.tail(90).to_csv(out / "solar_forecast.csv", index=False)
    logger.info("Forecast horizon rows: %d", 90)

if __name__ == "__main__":
    main()
'''


def write_prophet_unemp(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

Original Gists pulled FRED UNRATE via pandas_datareader. This companion uses a
synthetic unemployment-like monthly series so the example runs offline.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from prophet import Prophet

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(7)
    ds = pd.date_range("2010-01-01", "2024-10-01", freq="MS")
    y = 5.5 + 1.5 * np.sin(np.arange(len(ds)) / 18) + np.cumsum(rng.normal(0, 0.05, len(ds)))
    df = pd.DataFrame({{"ds": ds, "y": y}})
    m = Prophet(yearly_seasonality=True)
    m.fit(df)
    future = m.make_future_dataframe(periods=12, freq="MS")
    fcst = m.predict(future)
    fig = m.plot(fcst)
    fig.savefig(out / "unemployment_prophet.png", dpi=120); plt.close(fig)
    fcst.tail(12).to_csv(out / "unemployment_forecast.csv", index=False)
    logger.info("Wrote 12-month unemployment-style forecast")

if __name__ == "__main__":
    main()
'''


def write_tsfresh(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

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
    target = {{}}
    for i in range(n_series):
        t = np.arange(n_time)
        freq = 1 + (i % 2)
        val = np.sin(2 * np.pi * freq * t / n_time) + rng.normal(0, 0.1, n_time)
        rows.append(pd.DataFrame({{"id": i, "time": t, "value": val}}))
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
    pd.Series({{"accuracy": acc, "n_features": selected.shape[1]}}).to_csv(out / "tsfresh_metrics.csv")
    print({{"accuracy": acc, "n_features": int(selected.shape[1])}})

if __name__ == "__main__":
    main()
'''


def write_darts(title: str, url: str, files: list[Path]) -> str:
    _ = files
    return f'''"""Assembled companion for: {title}
{url}

Original Gists mixed FRED downloads, ExponentialSmoothing, ARIMA, N-BEATS, and
ensemble snippets. This runnable path uses synthetic data + ExponentialSmoothing
and ARIMA so the companion stays offline and fast. Full Gist sources are under gists/.
"""
from __future__ import annotations
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from darts import TimeSeries
from darts.models import ExponentialSmoothing, ARIMA
from darts.metrics import mae, rmse, mape

logger = logging.getLogger(__name__)

def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    out = Path("outputs"); out.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    dates = pd.date_range("2000-01-01", periods=120, freq="MS")
    values = 100 + np.cumsum(rng.normal(0.2, 1.0, len(dates)))
    series = TimeSeries.from_times_and_values(dates, values)
    train, val = series.split_before(0.8)

    model = ExponentialSmoothing()
    model.fit(train)
    forecast = model.predict(len(val))
    metrics = {{
        "mae": float(mae(val, forecast)),
        "rmse": float(rmse(val, forecast)),
        "mape": float(mape(val, forecast)),
    }}
    logger.info("ExpSmoothing metrics: %s", metrics)

    arima = ARIMA(p=1, d=1, q=1)
    arima.fit(train)
    arima_fc = arima.predict(len(val))
    logger.info("ARIMA MAE: %.3f", float(mae(val, arima_fc)))

    plt.figure(figsize=(10, 5))
    train.plot(label="train"); val.plot(label="val"); forecast.plot(label="exp_smooth")
    plt.legend(); plt.tight_layout()
    plt.savefig(out / "darts_forecast.png", dpi=120); plt.close()
    pd.Series(metrics).to_csv(out / "darts_metrics.csv")
    print(metrics)

if __name__ == "__main__":
    main()
'''


WRITERS = {
    "time-series-manipulation-with-pandas-in-python": write_pandas,
    "using-arrow-to-wrangle-dates-and-times-in-python": write_arrow,
    "n-beats-for-time-series-forecasting-in-python": write_nbeats,
    "nixtla-suite-for-time-series-forecasting-with-python": write_nixtla,
    "time-series-for-solar-power-production-with-prophet-in-python": write_prophet_solar,
    "time-series-for-unemployment-and-natural-gas-using-prophet-and-plotly-in-python": write_prophet_unemp,
    "tsfresh-for-time-series-feature-extraction-in-python": write_tsfresh,
    "using-darts-for-time-series-analysis-in-python": write_darts,
}


def find_writer(slug: str):
    for key, fn in WRITERS.items():
        if slug.startswith(key[:40]) or key.startswith(slug[:40]):
            return key, fn
    return None, None


def main() -> None:
    index_rows = []
    for a in articles:
        slug = a["slug"]
        key, writer = find_writer(slug)
        if writer is None:
            print("NO WRITER", slug)
            continue
        files = collect_py(slug)
        dest = ART / key
        (dest / "gists").mkdir(parents=True, exist_ok=True)
        for f in files:
            (dest / "gists" / f"code_{code_num(f):02d}.py").write_text(f.read_text())
        (dest / "run.py").write_text(writer(a["title"], a["url"], files))
        gist_list = "\n".join(
            f"- [{gid}](https://gist.github.com/kylejones200/{gid})" for gid in a["gist_ids"]
        )
        (dest / "README.md").write_text(
            f"""# {a['title']}

Medium: {a['url']}

## Run

```bash
python articles/{key}/run.py
```

## Gists assembled

{gist_list}

Original snippet files are under `gists/`.
"""
        )
        index_rows.append((key, a["title"], a["url"], len(files)))
        print("built", key, "gists", len(files))

    (ROOT / "ARTICLE_INDEX.md").write_text(
        "# Article companions\n\n"
        + "\n".join(
            f"- [`{k}`](articles/{k}/) — [{t}]({u}) — {n} gists"
            for k, t, u, n in index_rows
        )
        + "\n"
    )
    print("index", len(index_rows))


if __name__ == "__main__":
    main()
