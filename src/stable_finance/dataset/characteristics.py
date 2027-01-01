"""Trailing quantities the impact models read: dollar volume, volatilities, the time trend.

All of them are computed from daily closes and daily dollar volumes, so the
same functions serve a table of observations (through
:func:`~stable_finance.evaluation.inputs.evaluation_inputs`) and a day store
(through :func:`~stable_finance.dataset.datasets.market1t.daystore.market_from_days`).
Nothing here looks past a decision: a day enters a trailing window only once
the last name's close for it is in.
"""

from __future__ import annotations

import warnings

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "average_daily_dollar_volume",
    "daily_returns",
    "months_since_1926",
    "trailing_from_days",
    "volatilities",
]

#: Daily returns needed before a volatility is reported. Fewer make the
#: residual standard deviation a draw rather than an estimate.
MIN_DAYS = 20


def daily_returns(stamps, prices):
    """Each UTC day with a close-to-close return: its number, last stamp, and return."""
    day = stamps // 86_400
    last = np.r_[day[1:] != day[:-1], True]
    days, ends, closes = day[last], stamps[last], prices[last]
    with np.errstate(invalid="ignore", divide="ignore"):
        returns = closes[1:] / closes[:-1] - 1.0
    return days[1:], ends[1:], returns


def volatilities(daily, when, lookback, min_days: int = MIN_DAYS):
    """Idiosyncratic and market volatility, annualized in percent, as of each decision.

    ``daily`` holds one ``(days, ends, returns)`` triple per name, as
    :func:`daily_returns` gives them; ``when`` and ``lookback`` are in the
    units of ``ends``. Returns are aligned by day across names, and a day is
    known once the last of the names' closes for it is in, so no decision
    sees a day's cross-section before it is complete. The market is the
    equal-weighted mean of the names observed each day; each name's
    idiosyncratic volatility is the residual of its daily returns on it.
    """
    n_when = len(when)
    n_names = len(daily)
    idio = np.full((n_when, n_names), np.nan, dtype=np.float64)
    mvol = np.full(n_when, np.nan, dtype=np.float64)
    if n_when == 0 or n_names == 0:
        return idio, np.broadcast_to(mvol[:, None], idio.shape).copy()

    non_empty = [d for d, _, _ in daily if len(d)]
    days = (
        np.unique(np.concatenate(non_empty))
        if non_empty
        else np.zeros(0, dtype=np.int64)
    )
    panel = np.full((len(days), n_names), np.nan, dtype=np.float64)
    ends = np.zeros(len(days), dtype=np.int64)
    for j, (d, e, r) in enumerate(daily):
        if not len(d):
            continue
        rows = np.searchsorted(days, d)
        panel[rows, j] = r
        np.maximum.at(ends, rows, e)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # an all-NaN day is NaN
        market = np.nanmean(panel, axis=1) if len(days) else np.zeros(0)

    when_arr = np.asarray(when, dtype=np.int64)
    lo = np.searchsorted(ends, when_arr - lookback, side="right")
    hi = np.searchsorted(ends, when_arr, side="right")

    # Deduplicate identical [lo, hi) windows (e.g. all intraday decisions on one day).
    bounds = np.empty((n_when, 2), dtype=np.int64)
    bounds[:, 0] = lo
    bounds[:, 1] = hi
    uniq_bounds, inv = np.unique(bounds, axis=0, return_inverse=True)

    scale = np.sqrt(252.0) * 100.0
    finite_panel = np.isfinite(panel)
    finite_market = np.isfinite(market)
    uniq_mvol = np.full(len(uniq_bounds), np.nan, dtype=np.float64)
    uniq_idio = np.full((len(uniq_bounds), n_names), np.nan, dtype=np.float64)

    for u, (start, stop) in enumerate(uniq_bounds.tolist()):
        if stop - start < min_days:
            continue
        m = market[start:stop]
        ok_m = finite_market[start:stop]
        n_m = int(ok_m.sum())
        if n_m >= min_days and n_m > 1:
            uniq_mvol[u] = np.std(m[ok_m], ddof=1) * scale

        ok = finite_panel[start:stop] & ok_m[:, None]  # (W, M)
        n = ok.sum(axis=0)  # (M,)
        active = (n >= min_days) & (n > 2)
        if not active.any():
            continue
        mask = ok[:, active]  # (W, A)
        cnt = n[active].astype(np.float64)  # (A,)
        x = np.where(mask, m[:, None], 0.0)
        y = np.where(mask, panel[start:stop, active], 0.0)
        mx = x.sum(axis=0) / cnt
        my = y.sum(axis=0) / cnt
        dx = np.where(mask, m[:, None] - mx[None, :], 0.0)
        dy = np.where(mask, panel[start:stop, active] - my[None, :], 0.0)
        denom = cnt - 1.0
        var_x = (dx * dx).sum(axis=0) / denom
        cov_xy = (dx * dy).sum(axis=0) / denom
        beta = cov_xy / np.maximum(var_x, 1e-30)
        resid = np.where(mask, dy - beta[None, :] * dx, 0.0)
        r_mean = resid.sum(axis=0) / cnt
        centered = np.where(mask, resid - r_mean[None, :], 0.0)
        uniq_idio[u, active] = (
            np.sqrt((centered * centered).sum(axis=0) / (cnt - 2.0)) * scale
        )

    inv = inv.reshape(-1)
    mvol[:] = uniq_mvol[inv]
    idio[:] = uniq_idio[inv]
    return idio, np.broadcast_to(mvol[:, None], idio.shape).copy()


def months_since_1926(when):
    """The paper's time trend: months since June 1926, which is 1."""
    dates = np.asarray(when, dtype="datetime64[s]").astype("datetime64[M]")
    return (dates - np.datetime64("1926-06", "M")).astype(np.int64) + 1


def average_daily_dollar_volume(stamps, volume, price, when, lookback):
    """Dollar volume in ``(t - lookback, t]`` per distinct UTC day observed in it."""
    dollars = np.nan_to_num(volume * price, nan=0.0)
    total = np.concatenate([[0.0], np.cumsum(dollars)])
    day = stamps // 86_400
    new_day = np.r_[True, day[1:] != day[:-1]] if len(day) else np.zeros(0, bool)
    days_seen = np.concatenate([[0], np.cumsum(new_day)])
    lo = np.searchsorted(stamps, when - lookback, side="right")
    hi = np.searchsorted(stamps, when, side="right")
    # Days in the window: those starting inside it, plus the one straddling its start.
    n_days = days_seen[hi] - days_seen[lo] + (lo < hi).astype(np.int64) * (
        ~new_day[np.minimum(lo, max(len(day) - 1, 0))] if len(day) else 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n_days > 0, (total[hi] - total[lo]) / np.maximum(n_days, 1), np.nan)


def trailing_from_days(closes, dollars, lookback: int, min_days: int = MIN_DAYS
                       ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """``adv``, ``idio_vol`` and ``market_vol`` for each day of a day-by-day panel.

    ``closes`` and ``dollars`` are ``(days, names)``: each day's closing price
    and dollar volume per name, NaN where a name was not traded. Row ``r`` of
    each result uses only the ``lookback`` days before day ``r``, so the
    first row is NaN throughout and a decision on day ``r`` sees nothing of
    that day. Average daily dollar volume is the mean over the days in the
    window on which the name traded; the volatilities need ``min_days`` of
    daily returns in it.
    """
    closes = np.asarray(closes, dtype=np.float64)
    dollars = np.asarray(dollars, dtype=np.float64)
    if closes.ndim != 2 or dollars.shape != closes.shape:
        raise ValueError("closes and dollars must be (days, names) and alike")
    if lookback < 1:
        raise ValueError("lookback must be at least one day")
    n_days, n_names = closes.shape
    traded = np.isfinite(dollars) & (dollars > 0)
    total = np.concatenate([np.zeros((1, n_names)), np.cumsum(np.where(traded, dollars, 0.0), axis=0)])
    count = np.concatenate([np.zeros((1, n_names)), np.cumsum(traded, axis=0)])
    rows = np.arange(n_days)
    lo, hi = np.maximum(rows - lookback, 0), rows               # days [lo, hi) precede r
    n = count[hi] - count[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        adv = np.where(n > 0, (total[hi] - total[lo]) / np.maximum(n, 1), np.nan)
    index = np.arange(n_days, dtype=np.int64)
    daily = []
    for j in range(n_names):
        seen = np.flatnonzero(np.isfinite(closes[:, j]))
        if len(seen) < 2:
            daily.append((np.zeros(0, int), np.zeros(0, int), np.zeros(0)))
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            r = closes[seen[1:], j] / closes[seen[:-1], j] - 1.0
        daily.append((index[seen[1:]], index[seen[1:]], r))
    idio, mvol = volatilities(daily, rows - 1, lookback, min_days=min_days)
    return adv, idio, mvol
