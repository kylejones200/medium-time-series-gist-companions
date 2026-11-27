# Medium time-series Gist companions

Public monorepo that turns the eight “Verify Gists” Medium articles into
**one runnable example each**.

See [ARTICLE_INDEX.md](ARTICLE_INDEX.md).

## Why this exists

Those articles embed multiple Gists. Readers had to open each snippet separately
and invent the glue. Every article folder here has:

- `gists/` — original snippets, ordered by `code_N`
- `run.py` — one offline-friendly runnable path
- `README.md` — Medium URL + Gist links

Where the original depended on private CSVs or live FRED pulls, `run.py` uses a
labeled synthetic substitute so the workflow still executes.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[light]"
python articles/time-series-manipulation-with-pandas-in-python/run.py
python articles/using-arrow-to-wrangle-dates-and-times-in-python/run.py
```

Heavier extras:

```bash
pip install -e ".[prophet,tsfresh,nixtla,darts]"
python articles/time-series-for-solar-power-production-with-prophet-in-python/run.py
python articles/tsfresh-for-time-series-feature-extraction-in-python/run.py
python articles/nixtla-suite-for-time-series-forecasting-with-python/run.py
python articles/using-darts-for-time-series-analysis-in-python/run.py
python articles/n-beats-for-time-series-forecasting-in-python/run.py
```

## Articles covered

| Folder | Medium topic |
|--------|----------------|
| `n-beats-...` | N-BEATS |
| `nixtla-suite-...` | Nixtla / StatsForecast |
| `time-series-for-solar-...` | Solar + Prophet |
| `time-series-for-unemployment-...` | Unemployment + Prophet |
| `time-series-manipulation-...` | Pandas time series |
| `tsfresh-...` | TSFresh features |
| `using-arrow-...` | Arrow datetimes |
| `using-darts-...` | Darts |

## Rebuild from Gist API

```bash
# refresh raw_gists/ then:
python build_companions.py
```
