"""Trailing volatilities against the per-name covariance they vectorize."""

import numpy as np

from stable_finance.dataset.characteristics import volatilities


def test_vectorized_volatilities_matches_nested_cov():
    rng = np.random.default_rng(99)
    n_days, n_assets = 45, 12
    ret = rng.normal(0.0, 0.02, size=(n_days, n_assets))
    ret[5:8, 2] = np.nan
    ret[:, 11] = np.nan
    days_arr = np.arange(1, n_days + 1, dtype=np.int64)
    ends_arr = days_arr * 86_400
    daily = []
    for j in range(n_assets):
        ok = np.isfinite(ret[:, j])
        daily.append((days_arr[ok], ends_arr[ok], ret[ok, j]))
    # Repeat decision timestamps across intraday decisions sharing one trading day.
    when = np.repeat(ends_arr, 3) + np.tile(
        np.array([60, 1800, 3600], dtype=np.int64), n_days
    )
    lookback = 25 * 86_400

    got_idio, got_mkt = volatilities(daily, when, lookback=lookback, min_days=15)

    # Brute-force reference using np.cov per (decision, asset).
    ref_idio = np.full_like(got_idio, np.nan)
    ref_mkt = np.full_like(got_mkt, np.nan)
    mkt_all = np.nanmean(ret, axis=1)
    scale = np.sqrt(252.0) * 100.0
    for t, w in enumerate(when):
        lo = int(np.searchsorted(ends_arr, w - lookback, side="right"))
        hi = int(np.searchsorted(ends_arr, w, side="right"))
        m = mkt_all[lo:hi]
        m_ok = np.isfinite(m)
        if m_ok.sum() >= 15:
            ref_mkt[t, :] = np.std(m[m_ok], ddof=1) * scale
        for j in range(n_assets):
            r = ret[lo:hi, j]
            ok = np.isfinite(r) & m_ok
            if ok.sum() < 15:
                continue
            cov = np.cov(r[ok], m[ok], ddof=1)
            beta = cov[0, 1] / max(cov[1, 1], 1e-30)
            resid = r[ok] - beta * m[ok]
            ref_idio[t, j] = np.std(resid, ddof=2) * scale

    np.testing.assert_allclose(got_mkt, ref_mkt, rtol=1e-12, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(
        got_idio, ref_idio, rtol=1e-12, atol=1e-12, equal_nan=True
    )
