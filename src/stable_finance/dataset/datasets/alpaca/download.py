"""Download S&P 500 bars from Alpaca's market-data API, a month at a time.

    export APCA_API_KEY_ID=... APCA_API_SECRET_KEY=...
    sf-alpaca-download 2024-01 2024-02 --root /data/alpaca_1min
    sf-alpaca-download --start 2020-01 --end 2020-12 --timeframe 5Min

For each month this reads Alpaca's trading calendar (sessions and early
closes), takes the S&P 500 members in force on any day of the month (see
:mod:`~stable_finance.dataset.datasets.alpaca.spec`), and requests each
trading day's bars for all of them, resolving every symbol as of that day.
Bars outside the regular session are dropped unless ``--extended-hours``.
Each finished day is written atomically, so an interrupted run resumes at the
first missing day; ``month.json`` is written once the month is complete.

Keys come from ``APCA_API_KEY_ID`` and ``APCA_API_SECRET_KEY`` (Alpaca's own
names) and are never written to disk. The ``sip`` feed (all US exchanges) is
the default: Alpaca's free plan serves it for anything older than fifteen
minutes; ``--feed iex`` is the single-exchange alternative. ``--adjustment``
defaults to ``split``, so a split inside a lookback is not read as a return;
a later split rescales a stored month by one constant, which leaves its
returns unchanged.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

from stable_finance.dataset.datasets.alpaca.spec import (
    ALPACA_KEYS,
    BAR_COLUMNS,
    EASTERN_TIME,
    FIRST_MONTH,
    SP500_HISTORY_URL,
    Month,
    bar_seconds,
    month_members,
    month_path,
    months_between,
    parse_constituents,
    session_epochs,
    symbols,
)

DATA_URL = "https://data.alpaca.markets"
TRADING_URLS = ("https://paper-api.alpaca.markets", "https://api.alpaca.markets")

#: Symbols per bars request; keeps the URL well under any server's limit.
SYMBOLS_PER_REQUEST = 100
PAGE_LIMIT = 10_000


class AlpacaError(RuntimeError):
    pass


class AlpacaClient:
    """The two endpoints the store needs: the trading calendar and historical bars.

    Requests are spaced to stay under ``requests_per_minute`` (Alpaca's free
    plan allows 200) and retried with backoff on 429 and 5xx responses.
    """

    def __init__(self, key_id: str | None = None, secret: str | None = None, *,
                 requests_per_minute: float = 190, max_retries: int = 6,
                 data_url: str = DATA_URL, trading_urls: tuple[str, ...] = TRADING_URLS):
        self.key_id = key_id or os.environ.get("APCA_API_KEY_ID")
        self.secret = secret or os.environ.get("APCA_API_SECRET_KEY")
        if not self.key_id or not self.secret:
            raise AlpacaError("set APCA_API_KEY_ID and APCA_API_SECRET_KEY")
        self.interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self.data_url = data_url
        self.trading_urls = trading_urls
        self._last = 0.0

    def get(self, url: str, params: dict) -> object:
        query = urllib.parse.urlencode({k: v for k, v in params.items() if v is not None})
        request = urllib.request.Request(f"{url}?{query}", headers={
            "APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret,
            "Accept": "application/json"})
        for attempt in range(self.max_retries + 1):
            wait = self._last + self.interval - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            try:
                with urllib.request.urlopen(request, timeout=60) as response:
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                body = error.read().decode(errors="replace")[:300]
                if error.code == 429 or error.code >= 500:
                    if attempt < self.max_retries:
                        retry_after = error.headers.get("Retry-After")
                        time.sleep(float(retry_after) if retry_after else 2.0 ** attempt)
                        continue
                raise AlpacaError(f"HTTP {error.code} from {url}: {body}") from error
            except urllib.error.URLError as error:
                if attempt < self.max_retries:
                    time.sleep(2.0 ** attempt)
                    continue
                raise AlpacaError(f"{url}: {error.reason}") from error
        raise AlpacaError(f"{url}: retries exhausted")

    def calendar(self, start: str, end: str) -> list[dict]:
        """Trading sessions in ``[start, end]``. Paper keys and live keys use different hosts."""
        last: AlpacaError | None = None
        for base in self.trading_urls:
            try:
                return self.get(f"{base}/v2/calendar", {"start": start, "end": end})
            except AlpacaError as error:
                if "HTTP 401" not in str(error) and "HTTP 403" not in str(error):
                    raise
                last = error
        raise last

    def bars(self, tickers: list[str], *, start: str, end: str, timeframe: str,
             feed: str, adjustment: str, asof: str | None) -> dict[str, list[dict]]:
        """Every bar for ``tickers`` in ``[start, end]``, following pagination."""
        out: dict[str, list[dict]] = {}
        for i in range(0, len(tickers), SYMBOLS_PER_REQUEST):
            token = None
            while True:
                page = self.get(f"{self.data_url}/v2/stocks/bars", {
                    "symbols": ",".join(tickers[i:i + SYMBOLS_PER_REQUEST]),
                    "timeframe": timeframe, "start": start, "end": end,
                    "limit": PAGE_LIMIT, "adjustment": adjustment, "feed": feed,
                    "asof": asof, "sort": "asc", "page_token": token})
                for ticker, rows in (page.get("bars") or {}).items():
                    out.setdefault(ticker, []).extend(rows)
                token = page.get("next_page_token")
                if not token:
                    break
        return out


def _rfc3339(epoch: int) -> str:
    return dt.datetime.fromtimestamp(epoch, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _epoch(stamp: str) -> int:
    return int(dt.datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp())


def day_arrays(bars: dict[str, list[dict]], *, session: tuple[int, int],
               close: int, timeframe: str) -> dict[str, np.ndarray]:
    """Alpaca's bars for one day as the stored columns.

    Intraday bars are restamped at their end and kept only if they lie
    entirely inside ``session``; a daily bar is stamped at ``close``.
    """
    length = bar_seconds(timeframe)
    names = np.asarray(sorted(bars), dtype=str)
    stamps, which, values = [], [], []
    for index, ticker in enumerate(names):
        for row in bars[ticker]:
            start = _epoch(row["t"])
            end = close if length is None else start + length
            if length is not None and not (session[0] <= start and end <= session[1]):
                continue
            stamps.append(end)
            which.append(index)
            values.append([float(row.get(k, np.nan)) for k in ALPACA_KEYS])
    table = np.asarray(values, dtype=np.float64).reshape(-1, len(BAR_COLUMNS))
    out = {"timestamp": np.asarray(stamps, dtype=np.int64),
           "ticker": np.asarray(which, dtype=np.int32), "tickers": names}
    out.update({c: table[:, j] for j, c in enumerate(BAR_COLUMNS)})
    return out


def _write_atomic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    tmp = path.with_name(path.name + ".partial")
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(tmp, path)


def load_snapshots(source: str | None, root: Path) -> list[tuple[str, tuple[str, ...]]]:
    """The S&P 500 component history from a path or URL, cached in the store root.

    The cached copy is what every later month reads, so a store's membership
    does not shift when the upstream file is revised. Pass ``source`` to
    replace it.
    """
    cached = root / "sp500_constituents.csv"
    if source is None and cached.is_file():
        return parse_constituents(cached.read_text())
    source = source or SP500_HISTORY_URL
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=60) as response:
            text = response.read().decode()
    else:
        text = Path(source).read_text()
    snapshots = parse_constituents(text)
    root.mkdir(parents=True, exist_ok=True)
    cached.write_text(text)
    return snapshots


def resolve_asof(client: AlpacaClient, tickers: list[str], session: dict, *,
                 feed: str, today: dt.date) -> dict[str, str | None]:
    """The date to resolve each symbol as of, where the session's own date finds nothing.

    The membership history sometimes names a firm by a ticker it took later
    (BKNG for 2016's PCLN, SPGI for MHFI), and Alpaca resolves a symbol as of
    a date. Each ticker with no bars in the session's first hour as of its own
    day is tried as of the first of January of each later year, earliest
    first, then as of today (``None``), and keeps the first date that returns
    bars: the earliest is nearest the snapshot, so a ticker later reused by
    another firm still finds the firm the snapshot meant. Tickers found as of
    their own day are left out; ones found nowhere are left out too, and are
    simply absent from the store.
    """
    date = session["date"]
    open_ = session_epochs(date, session["open"], session["close"])[0]
    probe = {"start": _rfc3339(open_), "end": _rfc3339(open_ + 3600 - 1),
             "timeframe": "1Min", "feed": feed, "adjustment": "raw"}
    missing = set(tickers) - set(client.bars(tickers, asof=date, **probe))
    candidates = [f"{y}-01-01" for y in range(int(date[:4]) + 1, today.year + 1)] + [None]
    out: dict[str, str | None] = {}
    for when in candidates:
        if not missing:
            break
        found = set(client.bars(sorted(missing), asof=when, **probe))
        out.update({t: when for t in found})
        missing -= found
    return out


def download_month(client: AlpacaClient, root: str | Path, month: str, *,
                   snapshots: list[tuple[str, tuple[str, ...]]],
                   timeframe: str = "1Min", feed: str = "sip",
                   adjustment: str = "split", extended_hours: bool = False,
                   force: bool = False, today: dt.date | None = None,
                   log=print) -> dict:
    """Fetch one month into ``<root>/YYYY/MM/`` and return its ``month.json``.

    A complete month with the same settings is left alone; one with other
    settings is refused unless ``force``. Days that have not closed yet (by
    ``today``, Eastern time) are not fetched and leave the month incomplete.
    """
    m = Month.parse(month)
    if str(m) < FIRST_MONTH:
        raise ValueError(f"{m}: Alpaca's stock bars start at {FIRST_MONTH}")
    bar_seconds(timeframe)
    settings = {"timeframe": timeframe, "feed": feed, "adjustment": adjustment,
                "extended_hours": bool(extended_hours)}
    mdir = month_path(root, str(m))
    meta_path, settings_path = mdir / "month.json", mdir / "download.json"
    for path in (meta_path, settings_path):
        if path.is_file() and not force:
            stored = json.loads(path.read_text())
            stored = {k: stored.get(k) for k in settings}
            if stored != settings:
                raise ValueError(f"{path} was downloaded with {stored}, not {settings}; "
                                 "pass force=True (--force) to replace it")
    if meta_path.is_file() and not force and json.loads(meta_path.read_text()).get("complete"):
        log(f"{m}: complete, skipping")
        return json.loads(meta_path.read_text())
    mdir.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(settings))

    members = month_members(snapshots, str(m))
    tickers = symbols(members)
    today = today or dt.datetime.now(EASTERN_TIME).date()
    sessions = client.calendar(m.first_day.isoformat(), m.last_day.isoformat())
    open_days = [s for s in sessions if dt.date.fromisoformat(s["date"]) < today]
    asof = (resolve_asof(client, tickers, open_days[0], feed=feed, today=today)
            if open_days else {})
    if asof:
        log(f"{m}: resolved as of a later date: "
            + ", ".join(f"{t}@{a or 'today'}" for t, a in sorted(asof.items())))
    days, complete = [], len(open_days) == len(sessions)
    for s in open_days:
        date = s["date"]
        regular = session_epochs(date, s["open"], s["close"])
        extended = session_epochs(date, s.get("session_open", "0400"),
                                  s.get("session_close", "2000"))
        window = extended if extended_hours else regular
        path = mdir / f"{date}.npz"
        if force or not path.is_file():
            t0 = time.monotonic()
            if bar_seconds(timeframe) is None:
                start, end = date, date
            else:
                start, end = _rfc3339(window[0]), _rfc3339(window[1] - 1)
            groups: dict[str | None, list[str]] = {}
            for t in tickers:
                groups.setdefault(asof.get(t, date), []).append(t)
            bars = {}
            for when, group in groups.items():
                bars.update(client.bars(group, start=start, end=end, timeframe=timeframe,
                                        feed=feed, adjustment=adjustment, asof=when))
            arrays = day_arrays(bars, session=window, close=regular[1], timeframe=timeframe)
            _write_atomic(path, arrays)
            log(f"{date}: {len(arrays['timestamp']):,} bars, {len(arrays['tickers'])}"
                f"/{len(tickers)} names, {time.monotonic() - t0:.0f}s")
        with np.load(path, allow_pickle=False) as z:
            rows, returned = len(z["timestamp"]), len(z["tickers"])
        days.append({"date": date, "open": s["open"], "close": s["close"],
                     "session_open": s.get("session_open"),
                     "session_close": s.get("session_close"),
                     "file": path.name, "rows": rows, "names": returned})
    meta = {"month": str(m), **settings, "complete": complete,
            "source": "alpaca", "symbols": tickers, "members": members,
            "asof": asof, "days": days}
    meta_path.write_text(json.dumps(meta, indent=1))
    log(f"{m}: {len(days)} days, {sum(d['rows'] for d in days):,} bars"
        + ("" if complete else " (incomplete: month not over)"))
    return meta


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("months", nargs="*", help="YYYY-MM months to fetch")
    parser.add_argument("--start", help="first month, YYYY-MM (with --end)")
    parser.add_argument("--end", help="last month, YYYY-MM")
    parser.add_argument("--root", default=os.environ.get("ALPACA_DIR"),
                        help="store root (default: $ALPACA_DIR)")
    parser.add_argument("--timeframe", default="1Min", choices=["1Min", "5Min", "15Min",
                                                                "30Min", "1Day"])
    parser.add_argument("--feed", default="sip", choices=["sip", "iex"])
    parser.add_argument("--adjustment", default="split",
                        choices=["raw", "split", "dividend", "all"])
    parser.add_argument("--extended-hours", action="store_true",
                        help="keep pre- and post-market bars")
    parser.add_argument("--constituents", default=None,
                        help="S&P 500 component-history CSV (path or URL); "
                             "default: the cached copy, else fja05680/sp500")
    parser.add_argument("--requests-per-minute", type=float, default=190)
    parser.add_argument("--force", action="store_true", help="re-download existing days")
    args = parser.parse_args(argv)
    if not args.root:
        parser.error("--root (or $ALPACA_DIR) is required")
    months = list(args.months)
    if args.start or args.end:
        if not (args.start and args.end):
            parser.error("--start and --end go together")
        months += months_between(args.start, args.end)
    if not months:
        parser.error("name months, or --start and --end")
    root = Path(args.root)
    client = AlpacaClient(requests_per_minute=args.requests_per_minute)
    snapshots = load_snapshots(args.constituents, root)
    for month in sorted(set(months)):
        download_month(client, root, month, snapshots=snapshots, timeframe=args.timeframe,
                       feed=args.feed, adjustment=args.adjustment,
                       extended_hours=args.extended_hours, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
