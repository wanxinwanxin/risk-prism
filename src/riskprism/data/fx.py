"""Foreign-exchange rates, to convert reported amounts to US dollars.

Foreign private issuers (20-F filers) report in their home currency,
while market caps are in USD (US price x shares), so every ratio of a
reported amount to market cap needs the amount in USD. Rates come from
two public sources, downloaded once per build:

- the European Central Bank's euro reference rates (about 30
  currencies, daily since 1999), crossed through the euro to USD
  (source: ECB; free to reuse with attribution);
- the Federal Reserve's H.10 release, through FRED, for currencies the
  ECB does not publish: the Taiwan dollar (public domain).

Amounts in other currencies (CLP, COP, PEN, ARS, ...) cannot be
converted. They become missing, and the industry median fills the
descriptors that need them.
"""

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from riskprism.data.edgar import default_cache_dir

ECB_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
# FRED series in units of currency per USD, for currencies the ECB lacks
FRED_SERIES = {"TWD": "DEXTAUS"}

# A rate older than this, relative to the date asked for, is not used.
MAX_RATE_GAP_DAYS = 10


def parse_ecb(csv_text: str) -> pd.DataFrame:
    """ECB history (units per EUR) -> units of each currency per USD."""
    df = pd.read_csv(io.StringIO(csv_text), na_values=["N/A", ""])
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.set_index("Date").sort_index().apply(pd.to_numeric, errors="coerce")
    usd_per_eur = df.pop("USD")
    out = df.div(usd_per_eur, axis=0)
    out["EUR"] = 1.0 / usd_per_eur
    return out.dropna(how="all")


def parse_fred(csv_text: str, ccy: str) -> pd.Series:
    df = pd.read_csv(io.StringIO(csv_text), na_values=["."])
    dates = pd.to_datetime(df.iloc[:, 0])
    return pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").to_numpy(),
                     index=dates, name=ccy).dropna()


class FxRates:
    """Daily rates in units of currency per US dollar."""

    def __init__(self, table: pd.DataFrame | None = None):
        self.table = (table if table is not None else pd.DataFrame()).sort_index()
        self._cols = {c: self.table[c].dropna() for c in self.table.columns}

    @property
    def currencies(self) -> list[str]:
        return sorted(["USD", *self._cols])

    @classmethod
    def load(cls, cache_dir: Path | None = None, max_age_days: float = 3.0,
             verbose: bool = True) -> "FxRates":
        """Download (or read the cached) rate history. A source that fails
        is left out, and its currencies are then not converted."""
        cache = Path(cache_dir) if cache_dir else default_cache_dir() / "fx"
        cache.mkdir(parents=True, exist_ok=True)
        session = requests.Session()
        session.headers["User-Agent"] = "riskprism (github.com/wanxinwanxin/risk-prism)"

        def fetch(url: str, name: str) -> bytes | None:
            path = cache / name
            if path.exists() and (time.time() - path.stat().st_mtime) / 86400 < max_age_days:
                return path.read_bytes()
            try:
                resp = session.get(url, timeout=60)
                resp.raise_for_status()
            except requests.RequestException as exc:
                if verbose:
                    print(f"[riskprism] FX source unavailable ({url}): {exc}")
                return path.read_bytes() if path.exists() else None
            path.write_bytes(resp.content)
            return resp.content

        frames = []
        blob = fetch(ECB_URL, "eurofxref-hist.zip")
        if blob:
            with zipfile.ZipFile(io.BytesIO(blob)) as z:
                frames.append(parse_ecb(z.read(z.namelist()[0]).decode()))
        for ccy, series in FRED_SERIES.items():
            blob = fetch(FRED_URL.format(series=series), f"fred_{series}.csv")
            if blob:
                frames.append(parse_fred(blob.decode(), ccy).to_frame())
        table = pd.concat(frames, axis=1) if frames else pd.DataFrame()
        fx = cls(table)
        if verbose:
            print(f"[riskprism] FX rates: {len(fx.currencies)} currencies")
        return fx

    def per_usd(self, ccy: str, date: pd.Timestamp) -> float:
        """Units of ``ccy`` per USD on ``date`` (the last rate on or before it)."""
        if ccy == "USD":
            return 1.0
        s = self._cols.get(ccy)
        if s is None:
            return np.nan
        s = s.loc[:date]
        if s.empty or (date - s.index[-1]).days > MAX_RATE_GAP_DAYS:
            return np.nan
        return float(s.iloc[-1])

    def mean_per_usd(self, ccy: str, start: pd.Timestamp, end: pd.Timestamp) -> float:
        """Average units of ``ccy`` per USD over [start, end]."""
        if ccy == "USD":
            return 1.0
        s = self._cols.get(ccy)
        if s is None:
            return np.nan
        s = s.loc[start:end]
        if len(s) < 20:  # too few days for an average: the end rate
            return self.per_usd(ccy, end)
        return float(s.mean())

    def to_usd(self, value: float, ccy: str, end: pd.Timestamp,
               start: pd.Timestamp | None = None) -> float:
        """``value`` in ``ccy`` converted to USD: at the rate on ``end`` (a
        balance), or at the average rate over [start, end] (a flow)."""
        rate = self.per_usd(ccy, end) if start is None else self.mean_per_usd(ccy, start, end)
        return value / rate if np.isfinite(rate) and rate > 0 else np.nan
