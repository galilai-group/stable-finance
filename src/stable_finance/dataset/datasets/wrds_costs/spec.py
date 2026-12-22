"""What each stock-day cost to trade, from WRDS Intraday Indicators: the table and its rules.

THE TABLE. One row per stock-day, one parquet file per year under
``<root>/data/costs_YYYY.parquet``, with these columns (:data:`COLUMNS`):

``date``          the trading day, ``YYYY-MM-DD`` (str)
``ticker``        the symbol that day, CRSP / TAQ style: class shares with a dot
                  (``BRK.B``, ``BF.A``), Nasdaq's classes as one word (``CMCSA``)
``quoted_bp``     the quoted spread, ask - bid over the midpoint, TIME-weighted
                  over the regular session, in basis points (WRDS
                  ``quotedspread_percent_tw`` x 10,000). The whole spread: what
                  a round trip pays crossing it both ways.
``effective_bp``  the effective spread, 2 |price - mid| / mid at each trade,
                  DOLLAR-weighted over the session's trades, in basis points
                  (WRDS ``effectivespread_percent_dw`` x 10,000): what a round
                  trip actually paid on that stock-day, on average.
``efq_raw``       ``effective / quoted`` (computed from WRDS's two fractions in
                  float32), NaN unless the stock-day is USABLE: ``0 < quoted <
                  50%`` of the mid and ``effective > 0``. Not clipped.
``efq``           the EFQ charged under the default rules (:func:`charged_efq`):
                  ``efq_raw`` clipped to ``[0, 2]``, and where ``efq_raw`` is NaN
                  the day's median of the clipped values over the usable rows.
``efq_filled``    True where ``efq`` is that day's median, not the row's own.
``cost_bp``       the ROUND-TRIP cost in basis points of the price: ``efq x
                  quoted_bp``. A one-way trade pays half of it. It is the
                  effective spread with the two rules applied (equal to
                  ``effective_bp`` where the ratio is usable and at most 2).

The rows are every stock-day of the universe they were built for that WRDS
has a quote for; a stock-day the table does not list has no row at all.
WRDS's spreads are averages over the whole regular session, so the bp columns
are that day's average cost, not the cost at any one moment.

THE RULES, and what each option does (defaults reproduce the stored ``efq``
and the cost the causal-fwm-v1 policy heads were trained and graded at):

``cap``   the ratio is clipped to ``[0, cap]`` (default :data:`EFQ_CAP`, 2:
          about 3% of stock-days are over 2, the 99.9th percentile is over 10
          -- few trades, a print far from a stale quote). ``None`` keeps the
          raw ratio.
``fill``  a stock-day without a usable ratio, or not in the table at all, is
          charged ``"median"`` (default): the day's median of the clipped
          ratio over the table's usable rows that day (0.2-0.6% of the
          universe's stock-days); a number: that EFQ; ``None``: NaN.

TWO WAYS TO CHARGE IT. With quotes (Market-1T), the measured EFQ multiplies
the quoted spread at each decision: pass ``CostTable.on_grid("efq", ...)``
as ``run_backtest(..., efq=...)``. Without quotes (Alpaca bars), the cost in
basis points stands in for the spread: :func:`with_stock_day_cost` sets the
market's ``half_spread`` to ``cost_bp / 2 / 10,000`` for each decision's
stock-day, marked as estimated, so ``cost_model="cross"`` at ``efq=1`` (the
config default) charges ``cost_bp / 2`` per unit of weight on each side, and
``cost_bp`` for a round trip. Nothing else in the harness changes.

DEFAULT ROOT. Readers take ``root=None`` to mean ``$WRDS_COSTS_DIR`` when it
is set, else :data:`COSTS_HUB` (private: a token with read access is needed,
``hf auth login``). A Hub root downloads only the years read, into
``$STABLE_FINANCE_CACHE``.

SOURCE. WRDS Intraday Indicators (``taqmsec.wrds_iid_YYYY``), computed by WRDS
from millisecond TAQ. It is licensed data: the table is derived from it and
is shared only with named collaborators who may use it, not redistributed.
:mod:`stable_finance.dataset.datasets.wrds_costs.build` rebuilds it for anyone
with WRDS access.
"""

from __future__ import annotations

import datetime as dt
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike, NDArray

from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    cache_root,
    is_hub,
    parse_hub,
)
from stable_finance.dataset.market import MarketData

# ── the table ────────────────────────────────────────────────────────────────

#: Stored columns, in order.
COLUMNS = ("date", "ticker", "quoted_bp", "effective_bp", "efq_raw", "efq",
           "efq_filled", "cost_bp")

#: The clip on the ratio (the causal-fwm-v1 default).
EFQ_CAP = 2.0

#: A quoted spread at or over this fraction of the mid (50%) is not a usable
#: denominator: the stock-day's ratio is left NaN and filled.
QUOTED_MAX = 0.5

#: The years the stored table covers.
FIRST_YEAR, LAST_YEAR = 2009, 2024

#: The table on the Hub (private).
COSTS_HUB = "hf://datasets/Humzahm/wrds-stock-day-costs"

BP = 1e4


def default_root() -> str:
    """``$WRDS_COSTS_DIR`` when set, else :data:`COSTS_HUB`."""
    return os.environ.get("WRDS_COSTS_DIR") or COSTS_HUB


def year_file(root: str | Path, year: int) -> Path:
    return Path(root) / "data" / f"costs_{int(year)}.parquet"


def resolve_years(root: str | Path | None, years: Iterable[int]) -> Path:
    """A local directory holding ``root``'s files for ``years``.

    A local root is returned as is. A Hub spec downloads only those years
    (and the card) into ``$STABLE_FINANCE_CACHE`` and returns the copy.
    """
    root = root or default_root()
    if not is_hub(root):
        return Path(root)
    try:
        from huggingface_hub import snapshot_download
    except ModuleNotFoundError as error:
        raise ModuleNotFoundError(
            "Reading the cost table from the Hub requires `uv sync --extra hf`") from error
    repo_type, repo_id, revision, subdir = parse_hub(str(root))
    prefix = f"{subdir}/" if subdir else ""
    patterns = [f"{prefix}data/costs_{int(y)}.parquet" for y in years] + [f"{prefix}README.md"]
    local = cache_root() / repo_id.replace("/", "--")
    if revision:
        local = local.with_name(f"{local.name}@{revision}")
    snapshot_download(repo_id, repo_type=repo_type, revision=revision,
                      allow_patterns=patterns, local_dir=local)
    return local / subdir if subdir else local


# ── the rules ────────────────────────────────────────────────────────────────

def usable(quoted: ArrayLike, effective: ArrayLike) -> NDArray[np.bool_]:
    """Stock-days whose ratio is defined: ``0 < quoted < 50%`` and ``effective > 0``.

    ``quoted`` and ``effective`` are fractions of the mid, as WRDS gives
    them (bp / 10,000).
    """
    q = np.asarray(quoted)
    e = np.asarray(effective)
    with np.errstate(invalid="ignore"):
        return (q > 0) & (q < QUOTED_MAX) & (e > 0)


def raw_ratio(quoted_frac: ArrayLike, effective_frac: ArrayLike) -> NDArray[np.float32]:
    """``effective / quoted`` in float32 where :func:`usable`, else NaN.

    Both are WRDS's fractions of the mid (``..._percent_...`` columns, which
    are fractions despite the name). The division is done in float32, as the
    table was built.
    """
    q = np.asarray(quoted_frac, dtype=np.float32)
    e = np.asarray(effective_frac, dtype=np.float32)
    ok = usable(q, e)
    out = np.full(q.shape, np.nan, dtype=np.float32)
    out[ok] = e[ok] / q[ok]
    return out


def _check_rules(cap, fill) -> None:
    if cap is not None and not (np.isfinite(cap) and cap > 0):
        raise ValueError("cap must be a positive number or None")
    if not (fill is None or fill == "median"
            or (isinstance(fill, (int, float)) and not isinstance(fill, bool)
                and np.isfinite(fill) and fill >= 0)):
        raise ValueError("fill must be 'median', a non-negative number, or None")


def clip_ratio(ratio: ArrayLike, cap: float | None = EFQ_CAP) -> NDArray[np.float32]:
    """The ratio clipped to ``[0, cap]`` (NaN stays NaN); ``cap=None`` leaves it."""
    r = np.asarray(ratio, dtype=np.float32)
    return r.copy() if cap is None else np.clip(r, np.float32(0), np.float32(cap))


def day_fill(clipped: NDArray[np.float32], fill="median") -> np.float32:
    """The EFQ a day charges a stock-day without its own: see ``fill`` in the module doc.

    ``clipped`` is that day's clipped ratios over the usable rows (NaN-free).
    The median is numpy's, in float32, as the policy heads' trainer took it.
    """
    if fill is None:
        return np.float32(np.nan)
    if fill == "median":
        return np.median(clipped) if len(clipped) else np.float32(np.nan)
    return np.float32(fill)


def charged_efq(dates: ArrayLike, ratio: ArrayLike, *, cap: float | None = EFQ_CAP,
                fill="median") -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """``(efq, filled)`` per row: the ratio after the clip, and the day's fill where it is NaN.

    ``dates`` labels each row's day; the fill is computed per day from that
    day's own usable rows.
    """
    _check_rules(cap, fill)
    dates = np.asarray(dates).astype(str)
    clipped = clip_ratio(ratio, cap)
    filled = ~np.isfinite(clipped)
    out = clipped.copy()
    labels, index = np.unique(dates, return_inverse=True)
    for k in range(len(labels)):
        rows = index == k
        mine = rows & filled
        if mine.any():
            out[mine] = day_fill(clipped[rows & ~filled], fill)
    return out, filled


# ── reading it ───────────────────────────────────────────────────────────────

def load_year(year: int, root: str | Path | None = None,
              columns: Iterable[str] | None = None):
    """One year of the table as a pandas DataFrame, as stored (needs pandas and pyarrow)."""
    import pandas as pd

    local = resolve_years(root, [year])
    path = year_file(local, year)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no cost table for {year}")
    frame = pd.read_parquet(path, columns=None if columns is None else list(columns))
    for name in ("date", "ticker"):
        if name in frame:
            frame[name] = frame[name].astype(str)
    return frame


def decision_dates(decisions: ArrayLike) -> NDArray[np.str_]:
    """Each decision's trading day, ``YYYY-MM-DD`` in New York, from epoch seconds."""
    stamps = np.asarray(decisions)
    if stamps.dtype.kind == "M":
        stamps = stamps.astype("datetime64[s]").astype(np.int64)
    return np.asarray([dt.datetime.fromtimestamp(int(s), EASTERN_TIME).strftime("%Y-%m-%d")
                       for s in stamps.tolist()])


class CostTable:
    """The table for some years, looked up by day and ticker under explicit rules.

    ::

        table = CostTable([2023])                        # $WRDS_COSTS_DIR, else the Hub
        efq, found = table.efq("2023-03-01", ["AAPL", "MSFT", "NOTLISTED"])
        bp = table.cost_bp("2023-03-01", ["AAPL", "MSFT"])

    ``cap`` and ``fill`` are the rules of the module doc, applied to the
    stored ``efq_raw``; the defaults give back the stored ``efq`` exactly.
    A ticker the table does not list on a day gets the day's fill for its EFQ
    and NaN for anything in basis points (its spread is unknown). A day the
    table has no rows for is refused.
    """

    def __init__(self, years: Iterable[int], root: str | Path | None = None, *,
                 cap: float | None = EFQ_CAP, fill="median"):
        _check_rules(cap, fill)
        self.cap, self.fill = cap, fill
        years = sorted({int(y) for y in years})
        local = resolve_years(root, years)
        self.days: dict[str, tuple] = {}
        for year in years:
            frame = load_year(year, local, columns=["date", "ticker", "quoted_bp", "efq_raw"])
            for day, group in frame.groupby("date", sort=True):
                tickers = group["ticker"].to_numpy().astype(str)
                order = np.argsort(tickers, kind="stable")
                quoted = group["quoted_bp"].to_numpy(np.float32)[order]
                clipped = clip_ratio(group["efq_raw"].to_numpy(np.float32)[order], cap)
                own = np.isfinite(clipped)
                fill_value = day_fill(clipped[own], fill)
                efq = np.where(own, clipped, fill_value).astype(np.float32)
                self.days[str(day)] = (tickers[order], efq, own, quoted, fill_value)

    def _lookup(self, date: str, tickers: ArrayLike):
        if str(date) not in self.days:
            raise KeyError(f"{date}: the cost table has no rows that day")
        names, efq, own, quoted, fill_value = self.days[str(date)]
        tickers = np.asarray(tickers).astype(str)
        at = np.searchsorted(names, tickers).clip(max=max(len(names) - 1, 0))
        hit = (names[at] == tickers) if len(names) else np.zeros(len(tickers), bool)
        return at, hit, efq, own, quoted, fill_value

    def efq(self, date: str, tickers: ArrayLike) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
        """``(efq, own)``: each ticker's charged EFQ that day, and whether it is its own ratio.

        ``own`` is False where the day's fill was charged: the ticker is not
        in the table that day, or its row has no usable ratio.
        """
        at, hit, efq, own, _, fill_value = self._lookup(date, tickers)
        return (np.where(hit, efq[at], fill_value).astype(np.float32),
                hit & own[at])

    def quoted_bp(self, date: str, tickers: ArrayLike) -> NDArray[np.float64]:
        """Each ticker's session quoted spread in bp that day; NaN where not listed."""
        at, hit, _, _, quoted, _ = self._lookup(date, tickers)
        return np.where(hit, quoted[at].astype(np.float64), np.nan)

    def cost_bp(self, date: str, tickers: ArrayLike) -> NDArray[np.float64]:
        """Each ticker's ROUND-TRIP cost that day in bp of the price: ``efq x quoted_bp``.

        NaN where the table does not list the ticker that day: its spread is
        unknown, and the backtest reads NaN as a name that cannot be traded.
        """
        efq, _ = self.efq(date, tickers)
        return efq.astype(np.float64) * self.quoted_bp(date, tickers)

    def on_grid(self, field: str, decisions: ArrayLike, assets: ArrayLike) -> NDArray[np.float64]:
        """``(decision, asset)`` array of ``field`` for each decision's stock-day.

        ``field`` is ``"efq"``, ``"quoted_bp"`` or ``"cost_bp"``; ``decisions``
        are epoch seconds (or ``datetime64``), dated in New York.
        """
        reader = {"efq": lambda d, a: self.efq(d, a)[0], "quoted_bp": self.quoted_bp,
                  "cost_bp": self.cost_bp}.get(field)
        if reader is None:
            raise ValueError(f"field {field!r}; expected efq, quoted_bp or cost_bp")
        dates = decision_dates(decisions)
        assets = np.asarray(assets).astype(str)
        out = np.full((len(dates), len(assets)), np.nan)
        for day in np.unique(dates):
            out[dates == day] = reader(day, assets)
        return out


def with_stock_day_cost(market: MarketData, table: CostTable) -> MarketData:
    """``market`` with its ``half_spread`` replaced by half each stock-day's ``cost_bp``.

    For data without quotes: ``half_spread = cost_bp / 2 / 10,000``, a
    fraction of the price, marked as estimated. Under ``cost_model="cross"``
    at ``efq=1`` (the config default) a trade then pays ``cost_bp / 2`` bp
    per unit of weight, a round trip ``cost_bp``. A name the table does not
    list that day is NaN: not tradable at that decision. Every other column
    of ``market`` is kept as it was.
    """
    half = table.on_grid("cost_bp", market.decisions, market.assets) / (2 * BP)
    columns = dict(market.columns)
    columns["half_spread"] = half
    return MarketData(columns, market.decisions, market.assets,
                      market.estimated | {"half_spread"})
