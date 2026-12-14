import pandas as pd

from riskprism.data.prices import TiingoProvider, load_price_panel

# Shape of Tiingo's /tiingo/daily/{ticker}/prices response: raw and
# adjusted columns side by side.
TIINGO_ROWS = [
    {
        "date": "2024-01-02T00:00:00.000Z",
        "close": 185.64, "high": 188.44, "low": 183.885, "open": 187.15, "volume": 82488674,
        "adjClose": 184.29, "adjHigh": 187.07, "adjLow": 182.55, "adjOpen": 185.79,
        "adjVolume": 82488674, "divCash": 0.0, "splitFactor": 1.0,
    },
    {
        "date": "2024-01-03T00:00:00.000Z",
        "close": 184.25, "high": 185.88, "low": 183.43, "open": 184.22, "volume": 58414460,
        "adjClose": 182.91, "adjHigh": 184.53, "adjLow": 182.10, "adjOpen": 182.88,
        "adjVolume": 58414460, "divCash": 0.0, "splitFactor": 1.0,
    },
]


class _Resp:
    status_code = 200

    def __init__(self, rows):
        self._rows = rows

    def raise_for_status(self):
        pass

    def json(self):
        return self._rows


class _Session:
    def __init__(self, rows):
        self.rows = rows

    def get(self, url, params=None, timeout=None):
        return _Resp(self.rows)


def _provider(rows):
    p = TiingoProvider(api_key="test")
    p.session = _Session(rows)
    return p


def test_tiingo_uses_adjusted_columns_without_duplicates():
    df = _provider(TIINGO_ROWS).get_daily("AAPL", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"))
    assert list(df.columns) == ["close", "volume"]
    assert df.index.name == "date"
    assert df["close"].tolist() == [184.29, 182.91]  # adjClose, not the raw close
    assert df["volume"].tolist() == [82488674, 58414460]


def test_tiingo_frame_survives_the_parquet_cache(tmp_path):
    # Issue #2: the duplicate close/volume columns made to_parquet fail.
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05")
    close, volume = load_price_panel(["AAPL"], _provider(TIINGO_ROWS), start, end, cache_dir=tmp_path)
    assert (tmp_path / "AAPL.parquet").exists()
    assert close["AAPL"].tolist() == [184.29, 182.91]
    assert volume["AAPL"].tolist() == [82488674, 58414460]
    # second call reads the cache
    close2, _ = load_price_panel(["AAPL"], _provider([]), start, end, cache_dir=tmp_path)
    assert close2["AAPL"].tolist() == [184.29, 182.91]


def test_tiingo_empty_response():
    df = _provider([]).get_daily("ZZZZ", pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-05"))
    assert df.empty
    assert list(df.columns) == ["close", "volume"]
