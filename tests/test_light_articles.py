from pathlib import Path
import runpy

ROOT = Path(__file__).resolve().parents[1]
ARTICLES = ROOT / "articles"


def _run(slug: str, monkeypatch):
    article = ARTICLES / slug
    monkeypatch.chdir(article)
    runpy.run_path(str(article / "run.py"), run_name="__main__")
    assert (article / "outputs").exists()


def test_pandas_article(monkeypatch):
    _run("time-series-manipulation-with-pandas-in-python", monkeypatch)


def test_arrow_article(monkeypatch):
    _run("using-arrow-to-wrangle-dates-and-times-in-python", monkeypatch)
