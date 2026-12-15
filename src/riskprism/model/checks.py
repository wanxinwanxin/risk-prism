"""Sanity checks of a built model, run before it is published.

Issue #1 found three bugs in the hosted model that no build had caught:

- **SPY is centered.** Styles are standardized so that the cap-weighted
  estimation universe has exposure 0 on each. SPY holds most of that
  market cap, so each of its style exposures must be near 0: beyond
  ±0.2 is a warning, beyond ±0.3 a failure. A large shift means the cap
  weights are wrong (market caps that are 1,000x too large took over
  the weights). A small one is expected: SPY leaves out the universe's
  smaller names, so its size is about +0.2 in a healthy model, and its
  N-PORT weights can be five months old (DECISIONS.md §18).
- **Styles vary across the mega caps.** A style with about the same
  exposure for all 12 mega caps has collapsed (value was ~-0.01 for
  every name: a few extreme ratios set its scale).
- **Mega caps have a size exposure.** 0 is the fill for a missing market
  cap (META had no share count).

``riskprism-build`` runs them on every build and exits non-zero when one
fails or cannot run, so the weekly workflow stops before it publishes and
deploys.

SPY's weights come from its latest N-PORT filing (public domain): from
EDGAR directly when this machine can reach it, otherwise from the hosted
API, which resolves the same filing. GitHub's runners are blocked by
SEC's firewall, so the weekly build takes the second path. When neither
source answers, the SPY check reports as not run, which stops the build
too: the other two checks cannot see an off-center market.
"""

import argparse
import json
import statistics
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from riskprism.config import STYLE_FACTORS

MEGA_CAPS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META",
             "AVGO", "TSLA", "JPM", "XOM", "WMT", "KO"]
BENCHMARK_FUND = "SPY"
FUND_WARN = 0.2   # printed as a warning
FUND_LIMIT = 0.3  # fails the build
MIN_FUND_COVERAGE = 0.9
MIN_MEGA_CAP_STD = 0.02
DEFAULT_API = "https://risk-prism-production.up.railway.app/api/v1"


@dataclass
class CheckResult:
    name: str
    ok: bool | None  # None: the check could not run
    detail: str = ""
    warn: bool = False  # passed, but worth a look

    def line(self) -> str:
        flag = {True: "WARN" if self.warn else "ok", False: "FAIL", None: "SKIP"}[self.ok]
        return f"[{flag}] {self.name}" + (f": {self.detail}" if self.detail else "")


def fund_weights(ticker: str = BENCHMARK_FUND, use_edgar: bool = True,
                 api_url: str = DEFAULT_API, timeout: float = 60.0) -> tuple[dict[str, float], str]:
    """{ticker: weight} of a fund's latest N-PORT filing, and the source.

    Raises RuntimeError when neither EDGAR nor the hosted API answers.
    """
    errors = []
    if use_edgar:
        try:
            from riskprism.data.holdings import HoldingsClient

            h = HoldingsClient().holdings(ticker)
            if h.weights:
                return h.weights, f"EDGAR N-PORT as of {h.as_of}"
            errors.append("EDGAR: no resolved holdings")
        except Exception as exc:  # no User-Agent, blocked IP, no filing
            errors.append(f"EDGAR: {type(exc).__name__}: {exc}")
    url = f"{api_url.rstrip('/')}/funds/{ticker}/holdings"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            d = json.loads(resp.read())
        if d.get("weights"):
            return ({str(k): float(v) for k, v in d["weights"].items()},
                    f"N-PORT as of {d.get('as_of')} via {url}")
        errors.append(f"{url}: no weights")
    except Exception as exc:
        errors.append(f"{url}: {type(exc).__name__}: {exc}")
    raise RuntimeError("; ".join(errors))


def fund_check(exposures: pd.DataFrame, weights: dict[str, float] | None,
               fund: str = BENCHMARK_FUND, source: str = "") -> CheckResult:
    name = f"{fund} style exposures within ±{FUND_LIMIT}"
    if not weights:
        return CheckResult(name, None, f"no holdings ({source})" if source else "no holdings")
    w = pd.Series(weights, dtype=float)
    w = w[w > 0]
    covered = w.index.intersection(exposures.index)
    coverage = float(w[covered].sum() / w.sum()) if w.sum() > 0 else 0.0
    if coverage < MIN_FUND_COVERAGE:
        return CheckResult(name, False, f"the model covers only {coverage:.0%} of {fund}'s weight")
    wc = w[covered] / w[covered].sum()
    fx = exposures.loc[covered, STYLE_FACTORS].mul(wc, axis=0).sum()
    off = {s: round(float(fx[s]), 2) for s in STYLE_FACTORS if abs(fx[s]) >= FUND_LIMIT}
    near = {s: round(float(fx[s]), 2) for s in STYLE_FACTORS
            if FUND_WARN <= abs(fx[s]) < FUND_LIMIT}
    values = ", ".join(f"{s} {fx[s]:+.2f}" for s in STYLE_FACTORS)
    detail = f"{values} ({coverage:.0%} covered; {source})" if source else values
    if off:
        detail = f"not centered {off}; {detail}"
    elif near:
        detail = f"beyond ±{FUND_WARN} {near}; {detail}"
    return CheckResult(name, not off, detail, warn=bool(near) and not off)


def mega_cap_checks(exposures: pd.DataFrame) -> list[CheckResult]:
    rows = exposures.reindex([t for t in MEGA_CAPS if t in exposures.index])
    missing = [t for t in MEGA_CAPS if t not in exposures.index]
    note = f" ({', '.join(missing)} not covered)" if missing else ""
    zero = [t for t in rows.index if rows.at[t, "size"] == 0]
    size = CheckResult("mega caps have a size exposure", not zero and not missing,
                       (f"size is 0 for {', '.join(zero)}" if zero else "") + note)
    flat = [s for s in STYLE_FACTORS
            if statistics.pstdev(rows[s].astype(float)) < MIN_MEGA_CAP_STD]
    vary = CheckResult(f"styles vary across {len(rows)} mega caps", not flat and len(rows) >= 5,
                       f"constant {', '.join(flat)}" if flat else "")
    return [size, vary]


def run_checks(exposures: pd.DataFrame, use_edgar: bool = True,
               api_url: str = DEFAULT_API) -> list[CheckResult]:
    try:
        weights, source = fund_weights(BENCHMARK_FUND, use_edgar=use_edgar, api_url=api_url)
    except RuntimeError as exc:
        weights, source = None, str(exc)
    return [fund_check(exposures, weights, source=source), *mega_cap_checks(exposures)]


def failed(results: list[CheckResult], strict: bool = False) -> bool:
    """True when a check failed; with ``strict``, also when one could not
    run (a build must not publish what it could not check)."""
    return any(r.ok is False or (strict and r.ok is None) for r in results)


def main() -> None:
    p = argparse.ArgumentParser(description="Run the pre-publish model checks on an artifact directory.")
    p.add_argument("artifacts", help="Artifact directory")
    p.add_argument("--no-edgar", action="store_true", help="Take SPY's holdings from the hosted API")
    p.add_argument("--api", default=DEFAULT_API)
    args = p.parse_args()
    exposures = pd.read_parquet(Path(args.artifacts) / "exposures.parquet")
    results = run_checks(exposures, use_edgar=not args.no_edgar, api_url=args.api)
    for r in results:
        print(r.line())
    sys.exit(1 if failed(results) else 0)


if __name__ == "__main__":
    main()
