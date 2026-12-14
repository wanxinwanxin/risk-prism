import numpy as np
import pandas as pd

from riskprism.factors.transforms import process_exposure, standardize, winsorize_z


def test_winsorize_clips_outliers():
    s = pd.Series([0.0] * 50 + [1000.0])
    out = winsorize_z(s, z=3.0)
    assert out.max() < 1000.0


def test_standardize_cap_weighted_mean_zero_unit_std():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(5, 2, 500))
    cap = pd.Series(rng.lognormal(10, 1, 500))
    out = standardize(s, cap)
    w = cap / cap.sum()
    assert abs((out * w).sum()) < 1e-10
    assert abs(out.std() - 1.0) < 1e-10


def test_process_exposure_fills_missing_with_zero():
    s = pd.Series([1.0, 2.0, np.nan, 4.0])
    cap = pd.Series([1.0, 1.0, 1.0, 1.0])
    out = process_exposure(s, cap)
    assert out.iloc[2] == 0.0
    assert out.notna().all()


def test_a_few_absurd_values_do_not_collapse_the_scale():
    # issue #1: ratios over market caps of a few dollars (placeholder share
    # counts) set the std, and every normal name standardized to ~-0.01
    rng = np.random.default_rng(1)
    s = pd.Series(rng.lognormal(-1.0, 0.5, 2000))
    s.iloc[:4] = [3e8, 1e8, 4e7, 2e6]
    cap = pd.Series(rng.lognormal(10, 1, 2000))
    out = process_exposure(s, cap)
    normal = out.iloc[4:]
    assert normal.std() > 0.8  # the normal names keep their spread
    assert out.iloc[:4].max() < 6.0  # the absurd ones are clipped


def test_robust_preclip_leaves_clean_data_as_before():
    rng = np.random.default_rng(2)
    s = pd.Series(rng.normal(0, 1, 3000))
    assert np.allclose(winsorize_z(s), winsorize_z(s, robust_z=None))
