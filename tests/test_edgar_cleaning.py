"""EDGAR parsing and the point-in-time cleaning of issue #1: concept
merging, units and currencies, share-count sanity, staleness, foreign
private issuers."""

import numpy as np
import pandas as pd

from riskprism.data.edgar import (
    MAX_FACT_AGE_DAYS,
    Fundamentals,
    concept_series,
    latest_asof,
    merge_candidates,
    shares_asof,
    store_from_frame,
    store_to_frame,
)
from riskprism.data.fx import FxRates, parse_ecb, parse_fred


def _fact(end, filed, val, fp="Q2", start=None):
    e = {"end": end, "filed": filed, "val": val, "fp": fp}
    if start:
        e["start"] = start
    return e


def _series(rows, unit="shares"):
    df = pd.DataFrame(rows, columns=["end", "filed", "val"])
    df["end"], df["filed"] = pd.to_datetime(df["end"]), pd.to_datetime(df["filed"])
    df["unit"] = unit
    return df.sort_values(["filed", "end"]).reset_index(drop=True)


# ---- concepts, units, merging ------------------------------------------

def test_concept_series_keeps_units_and_filters_by_kind():
    facts = {"facts": {"us-gaap": {"Assets": {"units": {
        "USD": [_fact("2025-12-31", "2026-02-01", 100.0)],
        "JPY": [_fact("2025-12-31", "2026-02-01", 15000.0)],
        "pure": [_fact("2025-12-31", "2026-02-01", 0.5)],
    }}}}}
    df = concept_series(facts, "us-gaap", "Assets", kind="money")
    assert sorted(df["unit"]) == ["JPY", "USD"]  # "pure" is not money
    assert concept_series(facts, "us-gaap", "Assets", kind="shares").empty


def test_merge_takes_the_newer_tag_where_the_preferred_one_stopped():
    # Apple: Revenues until FY2017, then RevenueFromContractWith...
    old = _series([("2016-09-24", "2016-10-26", 215.6e9), ("2017-09-30", "2017-11-03", 229.2e9)], "USD")
    new = _series([("2018-09-29", "2018-11-05", 265.6e9), ("2025-09-27", "2025-10-31", 416.2e9)], "USD")
    merged = merge_candidates([old, new], money=True)
    assert latest_asof(merged, pd.Timestamp("2026-06-01")) == 416.2e9
    # a first-non-empty rule returned the stale FY2017 value (now NaN: too old)
    assert np.isnan(latest_asof(old, pd.Timestamp("2026-06-01")))


def test_merge_prefers_the_first_concept_for_the_same_period():
    a = _series([("2025-12-31", "2026-02-01", 1.0)], "USD")
    b = _series([("2025-12-31", "2026-02-01", 2.0), ("2026-03-31", "2026-05-01", 3.0)], "USD")
    merged = merge_candidates([a, b], money=True)
    assert merged.set_index("end").loc[pd.Timestamp("2025-12-31"), "val"] == 1.0
    assert latest_asof(merged, pd.Timestamp("2026-06-01")) == 3.0


def test_merge_keeps_one_currency():
    # a 20-F filer with a one-year USD convenience translation
    jpy = _series([("2023-03-31", "2023-06-20", 9.0e12), ("2024-03-31", "2024-06-20", 9.5e12),
                   ("2025-03-31", "2025-06-20", 1.0e13)], "JPY")
    usd = _series([("2025-03-31", "2025-06-20", 6.7e10)], "USD")
    merged = merge_candidates([pd.concat([jpy, usd])], money=True)
    assert set(merged["unit"]) == {"JPY"}


def test_multi_class_filer_gets_shares_from_weighted_average():
    # META-like: cover-page counts are per class (absent from company
    # facts); EPS shares are reported for both classes together
    facts = {"facts": {"us-gaap": {"WeightedAverageNumberOfSharesOutstandingBasic": {"units": {
        "shares": [_fact("2026-06-30", "2026-07-30", 2.52e9, start="2026-04-01")],
    }}}}}
    f = Fundamentals.from_facts(facts)
    assert f.asof(pd.Timestamp("2026-08-01"))["shares_out"] == 2.52e9


def test_stale_zero_cover_count_gives_way_to_a_current_count():
    # SPG-like: the last non-dimensional cover count is a 0 from 2010
    facts = {"facts": {
        "dei": {"EntityCommonStockSharesOutstanding": {"units": {"shares": [
            _fact("2010-03-31", "2010-05-10", 0.0)]}}},
        "us-gaap": {"CommonStockSharesOutstanding": {"units": {"shares": [
            _fact("2026-06-30", "2026-08-01", 3.26e8)]}}},
    }}
    f = Fundamentals.from_facts(facts)
    assert f.asof(pd.Timestamp("2026-09-01"))["shares_out"] == 3.26e8


# ---- share-count sanity ---------------------------------------------------

def test_shares_reject_placeholders_and_impossible_counts():
    d = pd.Timestamp("2026-09-01")
    assert np.isnan(shares_asof(_series([("2026-06-30", "2026-08-01", 1.0)]), d))      # 1 share
    assert np.isnan(shares_asof(_series([("2026-06-30", "2026-08-01", 0.0)]), d))      # zero
    assert np.isnan(shares_asof(_series([("2026-06-30", "2026-08-01", 5.74e11)]), d))  # LATAM ordinary
    s = _series([("2026-03-31", "2026-05-01", 3.0e9), ("2026-06-30", "2026-08-01", 100.0)])
    assert shares_asof(s, d) == 3.0e9  # placeholder skipped, the previous count stands


def test_shares_reject_a_thousandfold_scale_error():
    d = pd.Timestamp("2026-09-01")
    s = _series([("2025-12-31", "2026-02-01", 2.1355e9), ("2026-03-31", "2026-05-01", 2.1360e9),
                 ("2026-06-30", "2026-08-01", 2.1355e6)])  # tagged in thousands
    assert shares_asof(s, d) == 2.1360e9


def test_shares_keep_a_split():
    d = pd.Timestamp("2026-09-01")
    s = _series([("2025-12-31", "2026-02-01", 1.0e9), ("2026-03-31", "2026-05-01", 1.0e9),
                 ("2026-06-30", "2026-08-01", 1.0e10)])  # 10-for-1 split
    assert shares_asof(s, d) == 1.0e10


def test_stale_values_are_missing():
    s = _series([("2011-02-17", "2011-02-28", 943242.0)])  # BRK-B's class A count
    assert np.isnan(shares_asof(s, pd.Timestamp("2026-09-01")))
    fresh = pd.Timestamp("2011-02-17") + pd.Timedelta(days=MAX_FACT_AGE_DAYS - 10)
    assert shares_asof(s, fresh) == 943242.0


# ---- currencies ---------------------------------------------------------

def _fx():
    dates = pd.bdate_range("2024-01-01", "2026-12-31")
    return FxRates(pd.DataFrame({"JPY": 150.0, "EUR": 0.9}, index=dates))


def test_amounts_convert_to_usd():
    f = Fundamentals({
        "book_equity": _series([("2026-03-31", "2026-06-20", 1.5e12)], "JPY"),
        "net_income": _series([("2026-03-31", "2026-06-20", 3.0e11)], "JPY"),
    })
    d = pd.Timestamp("2026-07-01")
    out = f.asof(d, _fx())
    assert out["book_equity"] == 1.5e12 / 150.0
    assert abs(out["net_income"] - 3.0e11 / 150.0) < 1e-3  # average rate over the year
    assert np.isnan(f.asof(d)["book_equity"])  # no rates: not usable
    assert f.currency() == "JPY"


def test_unconvertible_currency_is_missing():
    f = Fundamentals({"book_equity": _series([("2026-03-31", "2026-06-20", 5.0e12)], "CLP")})
    assert np.isnan(f.asof(pd.Timestamp("2026-07-01"), _fx())["book_equity"])


def test_legacy_store_without_units_is_read_as_usd():
    frame = pd.DataFrame({"ticker": ["X"], "field": ["book_equity"],
                          "end": pd.to_datetime(["2026-03-31"]),
                          "filed": pd.to_datetime(["2026-05-01"]), "val": [7.0]})
    f = store_from_frame(frame)["X"]
    assert f.asof(pd.Timestamp("2026-06-01"), _fx())["book_equity"] == 7.0
    assert f.currency() is None


def test_store_roundtrip_keeps_units():
    f = Fundamentals({"book_equity": _series([("2026-03-31", "2026-06-20", 1.5e12)], "JPY")})
    back = store_from_frame(store_to_frame({"T": f}))["T"]
    assert back.currency() == "JPY"
    assert back.asof(pd.Timestamp("2026-07-01"), _fx())["book_equity"] == 1.0e10


def test_parse_fx_sources():
    ecb = "Date,USD,JPY,TWD,\n2026-01-02,1.10,165.0,N/A,\n2026-01-05,1.20,180.0,N/A,\n"
    t = parse_ecb(ecb)
    assert t.loc["2026-01-05", "JPY"] == 150.0  # 180 JPY/EUR over 1.2 USD/EUR
    assert abs(t.loc["2026-01-05", "EUR"] - 1 / 1.2) < 1e-12
    fred = "observation_date,DEXTAUS\n2026-01-02,31.5\n2026-01-05,.\n"
    s = parse_fred(fred, "TWD")
    assert list(s) == [31.5]


# ---- foreign private issuers --------------------------------------------

def test_annual_cover_counts_mark_a_foreign_filer():
    fpi = Fundamentals({"shares_out": _series([
        ("2024-03-31", "2024-06-25", 1.3e10), ("2025-03-31", "2025-06-18", 1.3e10),
        ("2026-03-31", "2026-06-10", 1.3e10)])})
    dom = Fundamentals({"shares_out": _series([
        ("2026-01-28", "2026-01-30", 1.5e10), ("2026-04-24", "2026-05-01", 1.5e10),
        ("2026-07-25", "2026-07-31", 1.5e10)])})
    one = Fundamentals({"shares_out": _series([("2026-07-25", "2026-07-31", 4.2e9)])})
    d = pd.Timestamp("2026-09-01")
    assert fpi.files_annually(d)
    assert not dom.files_annually(d)
    assert not one.files_annually(d)  # one count is no evidence
