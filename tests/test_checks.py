"""Pre-publish model checks (issue #1)."""

import numpy as np
import pandas as pd

import riskprism.model.checks as checks
from riskprism.config import STYLE_FACTORS
from riskprism.model.checks import MEGA_CAPS, failed, fund_check, mega_cap_checks, run_checks


def _exposures(seed=0):
    rng = np.random.default_rng(seed)
    names = MEGA_CAPS + [f"S{i:03d}" for i in range(200)]
    ex = pd.DataFrame(rng.normal(0, 1, (len(names), len(STYLE_FACTORS))),
                      index=names, columns=STYLE_FACTORS)
    return ex


def _spy(ex):
    w = pd.Series(1.0, index=ex.index)
    return (w / w.sum()).to_dict()


def test_healthy_model_passes():
    ex = _exposures()
    ex -= ex.mean()  # an equal-weighted fund is centered
    results = [fund_check(ex, _spy(ex)), *mega_cap_checks(ex)]
    assert all(r.ok and not r.warn for r in results), [r.line() for r in results]
    assert not failed(results)


def test_shifted_fund_fails():
    ex = _exposures()
    ex -= ex.mean()
    ex["beta"] -= 0.8  # issue #1: SPY beta -0.8
    r = fund_check(ex, _spy(ex))
    assert r.ok is False and "beta" in r.detail


def test_small_shift_warns_without_failing():
    ex = _exposures()
    ex -= ex.mean()
    ex["size"] += 0.23  # SPY leaves out the small caps: expected
    r = fund_check(ex, _spy(ex))
    assert r.ok is True and r.warn and "size" in r.detail
    assert r.line().startswith("[WARN]")
    assert not failed([r], strict=True)
    ex["size"] += 0.1  # 0.33: beyond the limit
    r = fund_check(ex, _spy(ex))
    assert r.ok is False and not r.warn


def test_low_coverage_fails():
    ex = _exposures()
    weights = {"ZZZ1": 0.5, "ZZZ2": 0.4, "AAPL": 0.1}
    assert fund_check(ex, weights).ok is False


def test_zero_size_and_constant_style_fail():
    ex = _exposures()
    ex.loc["META", "size"] = 0.0
    ex.loc[MEGA_CAPS, "value"] = -0.01
    size, vary = mega_cap_checks(ex)
    assert size.ok is False and "META" in size.detail
    assert vary.ok is False and "value" in vary.detail


def test_no_holdings_skips_without_failing(monkeypatch):
    def unavailable(*a, **k):
        raise RuntimeError("EDGAR: blocked; API: down")
    monkeypatch.setattr(checks, "fund_weights", unavailable)
    ex = _exposures()
    ex -= ex.mean()
    results = run_checks(ex)
    assert results[0].ok is None and "blocked" in results[0].detail
    assert not failed(results)
    assert failed(results, strict=True)  # the build does not publish unchecked
