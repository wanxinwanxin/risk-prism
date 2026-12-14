"""Exposure winsorization and standardization.

All statistics (winsorization bounds, cap-weighted mean, std) can be fit
on a subset of names — the estimation universe — and applied to the full
coverage universe, so illiquid tails don't distort the scale that liquid
names are measured on.
"""

import numpy as np
import pandas as pd


# MAD -> std for normally distributed data
_MAD_TO_SD = 1.4826
# mean absolute deviation -> std for normally distributed data (sqrt(pi/2))
_MEANAD_TO_SD = 1.2533


def robust_scale(x: pd.Series) -> tuple[float, float]:
    """Median and a robust std estimate (scaled MAD) of the finite values.

    When more than half of the values are identical the MAD is 0; the
    scaled mean absolute deviation from the median takes over then.
    """
    x = x[np.isfinite(x)]
    if x.empty:
        return np.nan, np.nan
    med = float(x.median())
    dev = (x - med).abs()
    sd = _MAD_TO_SD * float(dev.median())
    if sd == 0:
        sd = _MEANAD_TO_SD * float(dev.mean())
    return med, sd


def winsorize_z(s: pd.Series, z: float = 3.0, iterations: int = 2,
                fit: pd.Index | None = None, robust_z: float | None = 10.0) -> pd.Series:
    """Clip values beyond ``z`` standard deviations from the mean.

    First a robust pre-clip at ``robust_z`` robust standard deviations
    (scaled MAD) from the median, then the clip at ``z`` std from the
    mean, applied iteratively so extreme outliers do not inflate the
    first-pass std. The pre-clip only touches gross errors, so clean data
    is winsorized as before. Without it a handful of absurd values (ratios
    over a market cap of a few dollars, from a placeholder share count)
    inflated the std so much that even the iterated clip left them
    setting the scale, and every normal name standardized to the same
    value: the constant value exposure of issue #1. Bounds are computed
    on ``fit`` rows (default: all) and applied to every row.
    """
    out = s.astype(float).replace([np.inf, -np.inf], np.nan)
    ref = out.loc[out.index.intersection(fit)] if fit is not None else out
    if robust_z:
        med, rsd = robust_scale(ref)
        if np.isfinite(rsd) and rsd > 0:
            lo, hi = med - robust_z * rsd, med + robust_z * rsd
            out, ref = out.clip(lo, hi), ref.clip(lo, hi)
    for _ in range(iterations):
        mu = ref.mean()
        sd = ref.std()
        if not np.isfinite(sd) or sd == 0:
            return out
        out = out.clip(mu - z * sd, mu + z * sd)
        ref = ref.clip(mu - z * sd, mu + z * sd)
    return out


def standardize(s: pd.Series, mktcap: pd.Series,
                fit: pd.Index | None = None) -> pd.Series:
    """Standardize to cap-weighted mean 0 and equal-weighted std 1.

    The Barra convention: the cap-weighted market portfolio has zero
    exposure to every style factor. Location and scale come from ``fit``
    rows (default: all) and are applied to every row.
    """
    mktcap = mktcap.reindex(s.index)
    ref_idx = s.index.intersection(fit) if fit is not None else s.index
    sr, cr = s.loc[ref_idx], mktcap.loc[ref_idx]
    valid = sr.notna() & cr.notna() & (cr > 0)
    if valid.sum() < 2:
        return s * np.nan
    w = cr[valid] / cr[valid].sum()
    cw_mean = float((sr[valid] * w).sum())
    sd = (sr[valid] - cw_mean).std()
    if not np.isfinite(sd) or sd == 0:
        return (s - cw_mean) * np.nan
    return (s - cw_mean) / sd


def process_exposure(raw: pd.Series, mktcap: pd.Series, z: float = 3.0,
                     fit: pd.Index | None = None, robust_z: float | None = 10.0) -> pd.Series:
    """Winsorize, standardize, and fill missing exposures with 0 (market average)."""
    return standardize(winsorize_z(raw, z=z, fit=fit, robust_z=robust_z),
                       mktcap, fit=fit).fillna(0.0)
