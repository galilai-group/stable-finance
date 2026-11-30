"""Alpaca bars, described: their columns, the S&P 500 membership, and the store on disk.

SCHEMA. Alpaca's stock bars carry open, high, low, close, volume, the bar's
VWAP and its trade count, and no quotes. They map to the roles of the same
names, so the default price is the VWAP and costs on this data come from the
bar-spread estimate (``evaluation_inputs(..., spread_lookback=...)``), marked
as estimated, never from an observed touch.

TIMESTAMPS ARE BAR ENDS. Alpaca stamps a bar at its START; the store stamps
it when it became known, at its end, which is what
:func:`~stable_finance.evaluation.inputs.evaluation_inputs` reads. A
one-minute bar Alpaca labels 09:30 is stored at 09:31. A daily bar is stored
at that session's close.

MEMBERSHIP. A month downloads every name that was in the S&P 500 on any day
of it: the snapshot in force on the month's first day, plus every snapshot
dated inside the month. The source is the point-in-time component history of
github.com/fja05680/sp500, one row per change date with the full list; a
ticker reused by another firm is suffixed there with the month it stopped
(``AAL-199702``), and the suffix is dropped because Alpaca resolves a symbol
as of the day requested. Each day's snapshot is kept beside the bars, so a
reader can restrict any day to its own members.

STORE. ``<root>/YYYY/MM/`` holds one ``YYYY-MM-DD.npz`` per trading day and a
``month.json`` written last, which lists the days, the session hours, the
members by snapshot date and the download settings. A month without
``month.json`` is incomplete; downloading it again fetches only the days that
are missing.

DEFAULT ROOT. Readers take ``root=None`` to mean ``$ALPACA_DIR`` when it is
set, else :data:`ALPACA_HUB`, the one-minute store on the Hub (private: a
token with read access is needed, ``hf auth login``). A Hub root downloads
only the months read, into ``$STABLE_FINANCE_CACHE``.
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import os
import re
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from stable_finance.dataset.datasets.market1t.spec import (
    EASTERN_TIME,
    Month,
    next_month,
    resolve_root,
)
from stable_finance.dataset.schema import FeatureSchema

# ── schema ───────────────────────────────────────────────────────────────────

#: Stored column order, after ``timestamp`` and ``ticker``.
BAR_COLUMNS = ("open", "high", "low", "close", "volume", "vwap", "n_trades")

ALPACA_SCHEMA = FeatureSchema.from_roles(
    open="open", high="high", low="low", close="close",
    volume="volume", vwap="vwap", n_trades="n_trades",
)

#: Alpaca's bar keys, in :data:`BAR_COLUMNS` order.
ALPACA_KEYS = ("o", "h", "l", "c", "v", "vw", "n")

#: Timeframes the store accepts, and their length in seconds (``None``: one
#: session). Each intraday length divides 09:30-16:00 evenly, so no bar
#: straddles the open.
TIMEFRAMES: dict[str, int | None] = {
    "1Min": 60, "5Min": 300, "15Min": 900, "30Min": 1800, "1Day": None,
}

#: The first month Alpaca's historical stock bars cover.
FIRST_MONTH = "2016-01"

#: The S&P 500 one-minute store (2016-01 on, split-adjusted, SIP), on the Hub.
ALPACA_HUB = "hf://datasets/Humzahm/alpaca-sp500-1min"


def default_root() -> str:
    """``$ALPACA_DIR`` when set, else :data:`ALPACA_HUB`."""
    return os.environ.get("ALPACA_DIR") or ALPACA_HUB


def bar_seconds(timeframe: str) -> int | None:
    if timeframe not in TIMEFRAMES:
        raise ValueError(f"timeframe {timeframe!r}; expected one of {sorted(TIMEFRAMES)}")
    return TIMEFRAMES[timeframe]


# ── membership ───────────────────────────────────────────────────────────────

SP500_HISTORY_URL = ("https://raw.githubusercontent.com/fja05680/sp500/master/"
                     "S%26P%20500%20Historical%20Components%20%26%20Changes%20(Updated).csv")

_REUSED_SUFFIX = re.compile(r"-\d{6}$")


def parse_constituents(text: str) -> list[tuple[str, tuple[str, ...]]]:
    """``(date, tickers)`` snapshots from the component-history CSV, oldest first."""
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        tickers = sorted({_REUSED_SUFFIX.sub("", t.strip())
                          for t in row["tickers"].split(",") if t.strip()})
        rows.append((row["date"].strip(), tuple(tickers)))
    rows.sort()
    return rows


def month_members(snapshots: list[tuple[str, tuple[str, ...]]],
                  month: str) -> dict[str, list[str]]:
    """The snapshots in force during ``month``, keyed by the date each took effect.

    The first key is the snapshot in force on the month's first day (dated
    on or before it); the rest are dated inside the month.
    """
    first = f"{Month.parse(month)}-01"
    after = f"{next_month(month)}-01"
    prior = [s for s in snapshots if s[0] <= first]
    inside = [s for s in snapshots if first < s[0] < after]
    if not prior:
        raise ValueError(f"no S&P 500 snapshot on or before {first}")
    return {date: list(tickers) for date, tickers in [prior[-1], *inside]}


def members_on(members: dict[str, list[str]], date: str) -> list[str]:
    """The members in force on ``date``: the latest snapshot dated on or before it."""
    eligible = [d for d in members if d <= date]
    if not eligible:
        raise ValueError(f"no snapshot on or before {date}")
    return members[max(eligible)]


# ── store ────────────────────────────────────────────────────────────────────

def month_path(root: str | Path, month: str) -> Path:
    m = Month.parse(month)
    return Path(root) / f"{m.year:04d}" / f"{m.month:02d}"


def session_epochs(date: str, hhmm_open: str, hhmm_close: str) -> tuple[int, int]:
    """Epoch seconds of a session's open and close, from ET wall-clock ``HH:MM``."""
    day = dt.datetime.strptime(date, "%Y-%m-%d")

    def at(hhmm: str) -> int:
        hhmm = hhmm.replace(":", "")
        return int(day.replace(hour=int(hhmm[:2]), minute=int(hhmm[2:]),
                               tzinfo=EASTERN_TIME).timestamp())

    return at(hhmm_open), at(hhmm_close)


def read_month_meta(root: str | Path, month: str) -> dict:
    path = month_path(root, month) / "month.json"
    if not path.is_file():
        raise FileNotFoundError(f"{path}: month not downloaded (or incomplete)")
    return json.loads(path.read_text())


def load_month(month: str, root: str | Path | None = None, *,
               point_in_time: bool = False) -> dict[str, NDArray]:
    """One month of bars as columns ready for ``evaluation_inputs``.

    Returns ``timestamp`` (int64 epoch seconds, bar end), ``ticker`` (str)
    and :data:`BAR_COLUMNS`, sorted by timestamp then ticker::

        frame = load_month("2024-03")
        realized, market = evaluation_inputs(frame, ALPACA_SCHEMA, decisions, [300, 900],
                                             spread_lookback=1800)

    ``point_in_time`` keeps each day's rows only for that day's S&P 500
    members; by default a name added or removed mid-month is kept all month.
    ``root`` is a directory or a Hub spec (``hf://datasets/<org>/<repo>``);
    ``None`` is :func:`default_root`.
    """
    local = resolve_root(root or default_root(), f"{month}-01", f"{month}-01")
    meta = read_month_meta(local, month)
    mdir = month_path(local, month)
    parts: list[dict[str, NDArray]] = []
    for day in meta["days"]:
        with np.load(mdir / day["file"], allow_pickle=False) as z:
            names = z["tickers"]
            part = {"timestamp": z["timestamp"], "ticker": names[z["ticker"]]}
            part.update({c: z[c] for c in BAR_COLUMNS})
        if point_in_time:
            keep = np.isin(part["ticker"], members_on(meta["members"], day["date"]))
            part = {k: v[keep] for k, v in part.items()}
        parts.append(part)
    if not parts:
        return {"timestamp": np.empty(0, np.int64), "ticker": np.empty(0, str),
                **{c: np.empty(0) for c in BAR_COLUMNS}}
    frame = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((frame["ticker"], frame["timestamp"]))
    return {k: v[order] for k, v in frame.items()}


def decision_times(month: str, root: str | Path | None = None, step_seconds: int = 300, *,
                   skip_open_seconds: int | None = None,
                   stop_before_close_seconds: int = 0) -> NDArray[np.int64]:
    """Decision timestamps on each regular session of the month, every ``step_seconds``.

    The first decision is ``skip_open_seconds`` after the open (default: one
    step, so there is a bar to observe), the last at least
    ``stop_before_close_seconds`` before the close. Early closes come from
    Alpaca's calendar, stored with the month.
    """
    meta = read_month_meta(resolve_root(root or default_root(), f"{month}-01", f"{month}-01"),
                           month)
    skip = step_seconds if skip_open_seconds is None else skip_open_seconds
    out: list[int] = []
    for day in meta["days"]:
        start, end = session_epochs(day["date"], day["open"], day["close"])
        out.extend(range(start + skip, end - stop_before_close_seconds + 1, step_seconds))
    return np.asarray(out, dtype=np.int64)


def months_between(first: str, last: str) -> list[str]:
    cursor, stop, out = Month.parse(first), Month.parse(last), []
    while cursor <= stop:
        out.append(str(cursor))
        cursor = cursor.offset(1)
    return out


def symbols(members: dict[str, Iterable[str]]) -> list[str]:
    """Every name in any of the month's snapshots."""
    return sorted({t for tickers in members.values() for t in tickers})
