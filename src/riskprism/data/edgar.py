"""SEC EDGAR data client — fundamentals, tickers, and SIC codes.

EDGAR XBRL data is public domain, which is what makes an open-source
fundamental risk model with broad US coverage legally distributable.

SEC fair-access policy: max 10 requests/second and a descriptive
User-Agent header are required. Set RISKPRISM_EDGAR_UA to identify yourself.
"""

import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

TICKER_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
# Nightly bulk archives: one request for every company. SEC's WAF blocks
# sustained per-company crawling (thousands of API calls), so any build
# with a large universe MUST come through these instead.
BULK_URLS = {
    "facts": "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip",
    "subs": "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip",
}
_BULK_CACHE_PREFIX = {"facts": "facts", "subs": "subs"}

_UA_HELP = (
    "SEC EDGAR requires a User-Agent identifying you with a contact email "
    '(fair-access policy). Set RISKPRISM_EDGAR_UA, e.g. '
    '"my-project you@example.com", or pass user_agent= to EdgarClient.'
)

# Concept fallbacks, in order of preference. Chosen for near-universal
# coverage across filers rather than accounting precision — see
# docs/METHODOLOGY.md. ifrs-full entries pick up foreign private issuers
# (20-F filers). The candidates are merged per period end (the preferred
# concept wins where both report one), so a filer that moved to a newer
# tag keeps a current series: Apple's revenue moved from Revenues to
# RevenueFromContractWithCustomerExcludingAssessedTax in 2018, and a
# first-non-empty rule froze it at 2018.
CONCEPTS = {
    "book_equity": [
        ("us-gaap", "StockholdersEquity"),
        ("us-gaap", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"),
        ("ifrs-full", "Equity"),
    ],
    "total_assets": [("us-gaap", "Assets"), ("ifrs-full", "Assets")],
    "total_liabilities": [("us-gaap", "Liabilities"), ("ifrs-full", "Liabilities")],
    "net_income": [("us-gaap", "NetIncomeLoss"), ("us-gaap", "ProfitLoss"),
                   ("ifrs-full", "ProfitLoss")],
    "shares_out": [
        ("dei", "EntityCommonStockSharesOutstanding"),
        ("us-gaap", "CommonStockSharesOutstanding"),
        ("ifrs-full", "NumberOfSharesOutstanding"),
        # Multi-class filers (META, SPG, DDOG, ...) tag their cover-page
        # count per share class, and the company-facts API carries no
        # dimensional facts, so they have no current count above. The
        # weighted-average count behind EPS covers all classes together.
        ("us-gaap", "WeightedAverageNumberOfSharesOutstandingBasic"),
    ],
    "op_cashflow": [
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivities"),
        ("us-gaap", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"),
        ("ifrs-full", "CashFlowsFromUsedInOperatingActivities"),
    ],
    "revenues": [
        ("us-gaap", "Revenues"),
        ("us-gaap", "RevenueFromContractWithCustomerExcludingAssessedTax"),
        ("us-gaap", "RevenueFromContractWithCustomerIncludingAssessedTax"),
        ("us-gaap", "SalesRevenueNet"),
        ("ifrs-full", "Revenue"),
    ],
    "gross_profit": [("us-gaap", "GrossProfit"), ("ifrs-full", "GrossProfit")],
    "cost_of_revenue": [
        ("us-gaap", "CostOfRevenue"),
        ("us-gaap", "CostOfGoodsAndServicesSold"),
        ("us-gaap", "CostOfGoodsSold"),
        ("ifrs-full", "CostOfSales"),
    ],
    "dividends_paid": [
        ("us-gaap", "PaymentsOfDividendsCommonStock"),
        ("us-gaap", "PaymentsOfDividends"),
        ("ifrs-full", "DividendsPaidClassifiedAsFinancingActivities"),
    ],
}

# Flow (duration) concepts: only full-fiscal-year frames are kept, so
# point-in-time lookups never mix quarterly and annual magnitudes.
_DURATION_CONCEPTS = {"net_income", "op_cashflow", "revenues",
                      "gross_profit", "cost_of_revenue", "dividends_paid"}

# Share counts carry the "shares" unit; every other field is an amount of
# money, kept in one currency per field (see Fundamentals.from_facts).
SHARE_FIELDS = {"shares_out"}
MONEY_FIELDS = set(CONCEPTS) - SHARE_FIELDS

# A value whose period ended more than this long before the as-of date is
# treated as missing: the filer stopped reporting the concept (a stale
# tag), or the company stopped filing. Annual 20-F data is at most ~16
# months old when the next report is due.
MAX_FACT_AGE_DAYS = 730

# Share counts outside this range give no usable US market cap. Below:
# placeholders (1 share, 100 shares) and counts tagged in thousands; no
# exchange lists a company with so few shares (NYSE American requires
# 500,000 publicly held). Above: counts tagged in the wrong scale, and the
# ordinary shares behind high-ratio ADSs (one LATAM ADS is 2,000 shares);
# the largest US-listed share count is NVIDIA's ~24 billion.
MIN_SHARES = 1e5
MAX_SHARES = 5e10
# A share count about 1,000x away from the filer's other recent counts is
# a scale error (tagged in thousands, or thousands tagged as units), not a
# split: splits and reverse splits are far smaller ratios.
_SCALE_ERROR_LOG10 = (2.5, 3.5)


def default_cache_dir() -> Path:
    root = os.environ.get("RISKPRISM_CACHE")
    if root:
        return Path(root)
    return Path.home() / ".cache" / "riskprism"


class EdgarClient:
    """Throttled, disk-cached EDGAR JSON client."""

    def __init__(self, user_agent: str | None = None, cache_dir: Path | None = None,
                 min_interval: float = 0.25, cache_max_age_days: float = 7.0):
        ua = user_agent or os.environ.get("RISKPRISM_EDGAR_UA")
        if not ua:
            raise ValueError(_UA_HELP)
        self.session = requests.Session()
        self.session.headers["User-Agent"] = ua
        self.cache_dir = Path(cache_dir) if cache_dir else default_cache_dir() / "edgar"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = min_interval
        self.cache_max_age_days = cache_max_age_days
        self._last_request = 0.0
        self._consecutive_blocks = 0

    def _get_json(self, url: str, cache_key: str) -> dict:
        path = self.cache_dir / f"{cache_key}.json"
        if path.exists():
            age_days = (time.time() - path.stat().st_mtime) / 86400
            if age_days < self.cache_max_age_days:
                return json.loads(path.read_text())
        if self._consecutive_blocks >= 8:
            # WAF-blocked: cached data — even stale — always beats no data
            if path.exists():
                return json.loads(path.read_text())
            raise RuntimeError(
                "EDGAR has rejected 8 requests in a row — this IP appears to be "
                "blocked by SEC's WAF. Aborting instead of burning hours on retries."
            )
        last_exc: Exception | None = None
        for attempt in range(3):
            wait = self.min_interval - (time.monotonic() - self._last_request)
            if wait > 0:
                time.sleep(wait)
            try:
                resp = self.session.get(url, timeout=30)
            except requests.RequestException as exc:
                last_exc = exc
                time.sleep(2 * (attempt + 1))
                continue
            self._last_request = time.monotonic()
            if resp.status_code in (403, 429):
                # SEC's WAF intermittently blocks datacenter IPs (CI runners);
                # back off and retry before giving up.
                last_exc = requests.HTTPError(
                    f"EDGAR rejected the request ({resp.status_code}) for {url}. "
                    f"{_UA_HELP} Datacenter/CI IPs are sometimes blocked outright.",
                    response=resp,
                )
                time.sleep(3 * (attempt + 1))
                continue
            resp.raise_for_status()
            self._consecutive_blocks = 0
            path.write_text(resp.text)
            return resp.json()
        self._consecutive_blocks += 1
        if path.exists():  # stale cache beats no data
            return json.loads(path.read_text())
        raise last_exc

    def ticker_map(self) -> pd.DataFrame:
        """All EDGAR-registered tickers: columns [ticker, cik, title].

        The live file sits on www.sec.gov, whose WAF blocks many CI/cloud
        IPs. On failure, fall back to the snapshot bundled with the
        package (public domain; refreshed with releases) so automated
        builds always have a universe to start from.
        """
        try:
            raw = self._get_json(TICKER_URL, "company_tickers")
        except (requests.RequestException, RuntimeError) as exc:
            import gzip
            from importlib import resources

            print(f"[riskprism] live ticker file unavailable ({exc}); "
                  "using bundled snapshot")
            blob = (resources.files("riskprism.data")
                    / "company_tickers_snapshot.json.gz").read_bytes()
            raw = json.loads(gzip.decompress(blob))
        rows = [
            {"ticker": v["ticker"].upper(), "cik": int(v["cik_str"]), "title": v["title"]}
            for v in raw.values()
        ]
        return pd.DataFrame(rows)

    @property
    def is_blocked(self) -> bool:
        """True once the circuit breaker has tripped (WAF rejecting this IP)."""
        return self._consecutive_blocks >= 8

    def company_facts(self, cik: int) -> dict | None:
        try:
            return self._get_json(FACTS_URL.format(cik=cik), f"facts_{cik:010d}")
        except (requests.HTTPError, RuntimeError):
            return None

    def sic_code(self, cik: int) -> int | None:
        try:
            meta = self._get_json(SUBMISSIONS_URL.format(cik=cik), f"subs_{cik:010d}")
        except (requests.HTTPError, RuntimeError):
            return None
        sic = meta.get("sic")
        try:
            return int(sic) if sic else None
        except (TypeError, ValueError):
            return None


    # ---- bulk archives ---------------------------------------------------

    def _extract_bulk(self, zip_path, ciks: list[int], kind: str) -> int:
        """Extract the CIK members we need from a bulk zip into the cache."""
        import zipfile

        prefix = _BULK_CACHE_PREFIX[kind]
        extracted = 0
        with zipfile.ZipFile(zip_path) as z:
            members = set(z.namelist())
            for cik in ciks:
                member = f"CIK{cik:010d}.json"
                if member not in members:
                    continue
                (self.cache_dir / f"{prefix}_{cik:010d}.json").write_bytes(z.read(member))
                extracted += 1
        return extracted

    def bulk_prefetch(self, ciks: list[int], min_missing: int = 200,
                      verbose: bool = True) -> None:
        """Populate the cache for many CIKs from SEC's nightly bulk zips.

        One HTTP request per archive instead of one per company — the
        access pattern SEC's fair-access policy is designed around.
        Per-company crawling at universe scale reliably trips their WAF
        and gets the IP blocked. No-op when the cache is mostly warm.
        """
        for kind, url in BULK_URLS.items():
            prefix = _BULK_CACHE_PREFIX[kind]
            missing = [
                cik for cik in ciks
                if not (self.cache_dir / f"{prefix}_{cik:010d}.json").exists()
            ]
            if len(missing) < min_missing:
                continue
            zip_path = self.cache_dir / f"bulk_{kind}.zip"
            age_ok = (zip_path.exists()
                      and (time.time() - zip_path.stat().st_mtime) / 86400
                      < self.cache_max_age_days)
            if not age_ok:
                if verbose:
                    print(f"[riskprism] downloading SEC bulk {kind} archive "
                          f"({len(missing)} companies missing from cache)…")
                with self.session.get(url, stream=True, timeout=120) as resp:
                    if resp.status_code in (403, 429):
                        raise requests.HTTPError(
                            f"SEC bulk archive rejected ({resp.status_code}). {_UA_HELP}",
                            response=resp)
                    resp.raise_for_status()
                    tmp = zip_path.with_suffix(".part")
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_content(chunk_size=1 << 20):
                            fh.write(chunk)
                    tmp.rename(zip_path)
            n = self._extract_bulk(zip_path, missing, kind)
            if verbose:
                print(f"[riskprism] bulk {kind}: extracted {n}/{len(missing)} missing companies")


_SERIES_COLUMNS = ["end", "filed", "val", "unit"]


def _empty_series() -> pd.DataFrame:
    return pd.DataFrame(columns=_SERIES_COLUMNS)


def _is_currency(unit: str) -> bool:
    """EDGAR tags amounts of money with the ISO code of their currency."""
    return len(unit) == 3 and unit.isalpha() and unit.isupper()


def concept_series(facts: dict, taxonomy: str, tag: str, annual_only: bool = False,
                   kind: str | None = None) -> pd.DataFrame:
    """Point-in-time series for one XBRL concept.

    Returns columns [end, filed, val, unit] sorted by filed date.
    ``filed`` is the date the value became publicly known — the as-of
    lookups use it, not ``end``, to avoid lookahead bias. ``kind`` keeps
    only matching units: ``"money"`` (ISO currency codes) or ``"shares"``;
    None keeps every unit.
    """
    node = facts.get("facts", {}).get(taxonomy, {}).get(tag)
    if not node:
        return _empty_series()
    rows = []
    for unit, unit_entries in node.get("units", {}).items():
        if kind == "shares" and unit != "shares":
            continue
        if kind == "money" and not _is_currency(unit):
            continue
        for e in unit_entries:
            if "val" not in e or "end" not in e or "filed" not in e:
                continue
            if annual_only:
                if e.get("fp") != "FY":
                    continue
                start = e.get("start")
                if start:
                    span = (pd.Timestamp(e["end"]) - pd.Timestamp(start)).days
                    if not (300 <= span <= 400):
                        continue
            rows.append({"end": pd.Timestamp(e["end"]),
                         "filed": pd.Timestamp(e["filed"]),
                         "val": float(e["val"]),
                         "unit": unit})
    if not rows:
        return _empty_series()
    df = pd.DataFrame(rows).drop_duplicates(subset=["end", "filed", "unit"])
    return df.sort_values(["filed", "end"]).reset_index(drop=True)


def merge_candidates(frames: list[pd.DataFrame], money: bool) -> pd.DataFrame:
    """One series from a field's candidate concepts, in order of preference.

    Every period end takes the most preferred concept that reports it; a
    concept that is missing or stopped reporting leaves the gap to the
    next. Amounts of money keep one currency, the one with the most
    facts: a few 20-F filers add a one-year USD convenience translation
    next to their home currency, and a series that mixes the two has no
    usable history.
    """
    tagged = [f.assign(_prio=i) for i, f in enumerate(frames) if not f.empty]
    if not tagged:
        return _empty_series()
    df = pd.concat(tagged, ignore_index=True)
    if money and df["unit"].nunique() > 1:
        df = df[df["unit"] == df["unit"].value_counts().idxmax()]
    best = df.groupby("end")["_prio"].transform("min")
    df = df[df["_prio"] == best].drop(columns="_prio")
    return df.sort_values(["filed", "end"]).reset_index(drop=True)


class _Arrays:
    """One field's series as numpy arrays, in filing order: the build
    looks fields up for thousands of names on every formation date, and
    pandas row filtering per lookup made a cold rebuild too slow for CI."""

    __slots__ = ("end", "filed", "val", "unit")

    def __init__(self, df: pd.DataFrame):
        end = df["end"].to_numpy(dtype="datetime64[ns]")
        filed = df["filed"].to_numpy(dtype="datetime64[ns]")
        order = np.lexsort((end, filed))
        self.end, self.filed = end[order], filed[order]
        self.val = df["val"].to_numpy(dtype=float)[order]
        self.unit = (df["unit"].to_numpy(dtype=object)[order] if "unit" in df
                     else np.full(len(df), None, dtype=object))


_AGE = np.timedelta64(MAX_FACT_AGE_DAYS, "D")


def _latest_index(a: _Arrays, mask: np.ndarray) -> int | None:
    """Row of the latest period end among ``mask``; for that period, the
    latest filing (rows are in filing order)."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None
    e = a.end[idx]
    return int(idx[e == e.max()][-1])


def _visible_mask(a: _Arrays, as_of: pd.Timestamp) -> np.ndarray:
    """Rows known on ``as_of`` whose period ended within MAX_FACT_AGE_DAYS."""
    d = np.datetime64(as_of, "ns")
    return (a.filed <= d) & (a.end >= d - _AGE)


def _latest_value(a: _Arrays, as_of: pd.Timestamp) -> int | None:
    return _latest_index(a, _visible_mask(a, as_of)) if a.val.size else None


def _shares_value(a: _Arrays, as_of: pd.Timestamp) -> float:
    if not a.val.size:
        return np.nan
    mask = _visible_mask(a, as_of) & (a.val >= MIN_SHARES) & (a.val <= MAX_SHARES)
    if mask.sum() >= 3:
        idx = np.flatnonzero(mask)
        lg = np.log10(a.val[idx])
        dev = np.abs(lg - np.median(lg))
        lo, hi = _SCALE_ERROR_LOG10
        mask[idx[(dev >= lo) & (dev <= hi)]] = False
    i = _latest_index(a, mask)
    return np.nan if i is None else float(a.val[i])


def latest_asof(series: pd.DataFrame, as_of: pd.Timestamp) -> float:
    """Most recent period-end value filed on or before ``as_of``.

    NaN when the latest known period ended more than MAX_FACT_AGE_DAYS
    before ``as_of`` (a concept the filer no longer reports).
    """
    a = _Arrays(series)
    i = _latest_value(a, as_of)
    return np.nan if i is None else float(a.val[i])


def shares_asof(series: pd.DataFrame, as_of: pd.Timestamp) -> float:
    """Latest plausible share count filed on or before ``as_of``.

    Drops counts outside [MIN_SHARES, MAX_SHARES] (placeholders, zeros,
    scale errors, ordinary shares behind high-ratio ADSs) and, among the
    filer's other recent counts, any count about 1,000x away from their
    median (a scale error). NaN when no count is left: the market cap is
    then unknown, which is better than one off by a factor of 1,000.
    """
    return _shares_value(_Arrays(series), as_of)


class Fundamentals:
    """Point-in-time fundamental store for a single company."""

    def __init__(self, series: dict[str, pd.DataFrame]):
        self.series = series
        self._arrays: dict[str, _Arrays] = {}

    def _a(self, field: str) -> _Arrays:
        a = self._arrays.get(field)
        if a is None:
            a = self._arrays[field] = _Arrays(self.series[field])
        return a

    @classmethod
    def from_facts(cls, facts: dict) -> "Fundamentals":
        series = {}
        for field, candidates in CONCEPTS.items():
            annual_only = field in _DURATION_CONCEPTS
            kind = "shares" if field in SHARE_FIELDS else "money"
            frames = [concept_series(facts, taxonomy, tag, annual_only=annual_only, kind=kind)
                      for taxonomy, tag in candidates]
            series[field] = merge_candidates(frames, money=kind == "money")
        return cls(series)

    def asof(self, date: pd.Timestamp, fx=None) -> dict[str, float]:
        """Latest known value of every field as of ``date``.

        Amounts in another currency are converted to USD with ``fx`` (an
        ``riskprism.data.fx.FxRates``): balances at the rate of their
        period end, annual flows at the average rate of their fiscal
        year. Without ``fx``, or without a rate for the currency, they
        are NaN. Amounts with no recorded unit (stores written before
        0.10) are taken as USD.
        """
        out = {}
        for field in self.series:
            a = self._a(field)
            if field in SHARE_FIELDS:
                out[field] = _shares_value(a, date)
                continue
            i = _latest_value(a, date)
            if i is None:
                out[field] = np.nan
                continue
            val, unit = float(a.val[i]), a.unit[i]
            if isinstance(unit, str) and unit and unit != "USD":
                end = pd.Timestamp(a.end[i])
                start = end - pd.DateOffset(years=1) if field in _DURATION_CONCEPTS else None
                val = fx.to_usd(val, unit, end, start) if fx is not None else np.nan
            out[field] = val
        return out

    def files_annually(self, date: pd.Timestamp, years: int = 4) -> bool:
        """True for a foreign private issuer, judged from its share counts.

        Domestic filers report a share count on every 10-Q and 10-K
        cover, at changing dates. A 20-F or 40-F filer reports one a
        year, on the annual report's cover, always at its fiscal year
        end: two or more counts in ``years``, all on the same day of the
        year. The stored fundamentals keep no form types, so the dates
        are the evidence that works for every build.
        """
        df = self.series.get("shares_out")
        if df is None or df.empty:
            return False
        known = df[(df["filed"] <= date) & (df["end"] >= date - pd.DateOffset(years=years))]
        ends = pd.to_datetime(known["end"]).drop_duplicates()
        return len(ends) >= 2 and ends.dt.strftime("%m-%d").nunique() == 1

    def currency(self) -> str | None:
        """Reporting currency of the amounts of money: an ISO code,
        ``"mixed"`` when fields disagree, or None when unknown (no money
        facts, or a store written before units were recorded)."""
        units: set[str] = set()
        for field in MONEY_FIELDS:
            df = self.series.get(field)
            if df is None or df.empty or "unit" not in df:
                continue
            units |= {u for u in df["unit"].dropna().unique() if u}
        if not units:
            return None
        return units.pop() if len(units) == 1 else "mixed"

    def history_asof(self, field: str, date: pd.Timestamp,
                     max_periods: int = 5) -> pd.Series:
        """Annual values per fiscal period, point-in-time as of ``date``.

        Only filings with ``filed <= date`` are visible; the latest filing
        wins per fiscal period end. Returns up to ``max_periods`` values
        indexed by period end, oldest first — the input for trend
        descriptors like sales growth. Empty when the latest period ended
        more than MAX_FACT_AGE_DAYS before ``date``.
        """
        if field not in self.series or self.series[field].empty:
            return pd.Series(dtype=float)
        a = self._a(field)
        d = np.datetime64(date, "ns")
        known = a.filed <= d
        if not known.any():
            return pd.Series(dtype=float)
        e, v = a.end[known], a.val[known]
        if e.max() < d - _AGE:
            return pd.Series(dtype=float)
        # last filing per period end: first occurrence in reversed order
        ends, first_rev = np.unique(e[::-1], return_index=True)
        vals = v[::-1][first_rev]
        return pd.Series(vals[-max_periods:], index=pd.DatetimeIndex(ends[-max_periods:]))

    def to_frame(self, ticker: str) -> pd.DataFrame:
        frames = []
        for field, df in self.series.items():
            if df.empty:
                continue
            f = df.copy()
            if "unit" not in f:
                f["unit"] = None
            f["ticker"], f["field"] = ticker, field
            frames.append(f)
        if not frames:
            return pd.DataFrame(columns=["ticker", "field", *_SERIES_COLUMNS])
        return pd.concat(frames)[["ticker", "field", *_SERIES_COLUMNS]]


def store_to_frame(store: dict[str, "Fundamentals"]) -> pd.DataFrame:
    """Serialize a {ticker: Fundamentals} store into one long DataFrame.

    Distilled from EDGAR XBRL (public domain), so this ships inside the
    model artifacts — which lets CI builds run even when SEC's WAF blocks
    the runner's IP: fundamentals fall back to the prior release's store.
    ``unit`` is the XBRL unit (ISO currency code or "shares"); stores
    written before 0.10 have no unit column.
    """
    frames = [f.to_frame(t) for t, f in store.items()]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=["ticker", "field", *_SERIES_COLUMNS])
    return pd.concat(frames, ignore_index=True)


def store_from_frame(df: pd.DataFrame) -> dict[str, "Fundamentals"]:
    if "unit" not in df.columns:  # written before 0.10: units unknown
        df = df.assign(unit=None)
    empty = _empty_series()
    store: dict[str, Fundamentals] = {}
    for ticker, tdf in df.groupby("ticker"):
        series = {
            field: fdf[_SERIES_COLUMNS].sort_values(["filed", "end"]).reset_index(drop=True)
            for field, fdf in tdf.groupby("field")
        }
        for field in CONCEPTS:  # fields with no filings round-trip as empty
            series.setdefault(field, empty)
        store[str(ticker)] = Fundamentals(series)
    return store
