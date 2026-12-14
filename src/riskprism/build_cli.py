"""CLI entry point: riskprism-build."""

import argparse
import sys
from pathlib import Path

from riskprism.model.build import build_model


def main() -> None:
    p = argparse.ArgumentParser(
        prog="riskprism-build",
        description="Build US equity factor risk model artifacts from public data.",
    )
    p.add_argument("--tickers", nargs="*", default=None,
                   help="Explicit ticker list (default: EDGAR universe)")
    p.add_argument("--max-names", type=int, default=None,
                   help="Cap universe size (EDGAR ordering ~ market cap)")
    p.add_argument("--provider", default="yahoo", choices=["yahoo", "stooq", "tiingo"])
    p.add_argument("--start", default=None, help="History start (default: 4y before end)")
    p.add_argument("--end", default=None, help="History end (default: today)")
    p.add_argument("--out", default="artifacts", help="Artifact output directory")
    p.add_argument("--prior", default=None,
                   help="Previous build's artifact directory: append new weeks to its "
                        "history (capture-forward) instead of rebuilding from scratch")
    p.add_argument("--skip-checks", action="store_true",
                   help="Do not run the pre-publish model checks (riskprism.model.checks)")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    meta = build_model(
        tickers=args.tickers,
        provider=args.provider,
        start=args.start,
        end=args.end,
        max_names=args.max_names,
        artifacts_dir=args.out,
        prior_artifacts=args.prior,
        verbose=not args.quiet,
    )
    if args.skip_checks:
        return

    import pandas as pd

    from riskprism.model.checks import failed, run_checks

    exposures = pd.read_parquet(Path(args.out) / "exposures.parquet")
    # a build that could not reach EDGAR for fundamentals cannot reach it
    # for SPY's holdings either: go straight to the hosted API
    results = run_checks(exposures, use_edgar=meta.get("fundamentals_live", 0) > 0)
    print("[riskprism] model checks:")
    for r in results:
        print(f"  {r.line()}")
    # a check that could not run stops the build too: only the SPY check
    # sees a market that is off-center (issue #1: SPY beta -0.8)
    if failed(results, strict=True):
        sys.exit("[riskprism] model checks failed or could not run: not publishing "
                 "this build (artifacts are written; rerun with --skip-checks to override)")


if __name__ == "__main__":
    main()
