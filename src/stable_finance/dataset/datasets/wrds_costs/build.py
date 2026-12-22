"""Rebuild the stock-day cost table from WRDS Intraday Indicators, and publish it.

    sf-wrds-costs-build pull  --out /data/wrds_iid [--universe universe.parquet] [--years 2009 2024]
    sf-wrds-costs-build table --extract /data/wrds_iid --out /data/wrds_costs [--years 2009 2024]
    sf-wrds-costs-build publish --root /data/wrds_costs [--repo Humzahm/wrds-stock-day-costs]

PULL (needs WRDS access and ``uv sync --extra wrds``). Reads
``taqmsec.wrds_iid_YYYY`` -- WRDS Intraday Indicators, computed by WRDS from
millisecond TAQ, one row per symbol and day, regular session -- over a
read-only connection (the WRDS user and password from ``~/.pgpass``, or
``$PGPASSFILE``, for :data:`WRDS_HOST`), and writes the raw extract
``<out>/spreads_YYYY.parquet``: ``date``, ``ticker`` and the WRDS columns in
:data:`WRDS_COLUMNS` under short names. That extract is WRDS data and stays
on the machine that pulled it.

The ticker is TAQ's root plus a dotted suffix (``BRK.B``). With
``--universe`` (a parquet with ``date`` and ``ticker``, one row per stock-day
to keep, plus any other columns to carry along) only those stock-days are
kept, matched on the day and the ticker, where a suffixed symbol is also
tried without its dot (Nasdaq's classes: root ``CMCS`` + suffix ``A`` is
CRSP's ``CMCSA``); a stock-day of the universe that WRDS lacks is kept with
NaN spreads. The stored table was built for the causal-fwm-v1 universe: NYSE,
AMEX and Nasdaq common stock with a previous close of at least $5 (CRSP).
Without ``--universe`` every WRDS symbol-day is kept, dotted form only.

TABLE (no WRDS access needed, only an extract). Derives the published
columns of :data:`~stable_finance.dataset.datasets.wrds_costs.spec.COLUMNS`
from an extract, per the rules in
:mod:`~stable_finance.dataset.datasets.wrds_costs.spec`, and writes
``<out>/data/costs_YYYY.parquet`` and the dataset card ``<out>/README.md``.
A stock-day is a row when WRDS has either of its two spreads.

PUBLISH (needs ``uv sync --extra hf`` and a token with write access). Creates
the Hub dataset PRIVATE if it does not exist, refuses to upload into one that
is public, uploads the table and the card, and checks it is still private.

PROVENANCE. ``pull`` is causal-fwm-v1's ``scripts/v2/pull_wrds_spreads.py``
and ``wrds_connect.py``, ported with the universe made optional; ``table``
reproduces its ``scripts/v2/efq_table.py`` (the ``efq`` column is that
script's output, with the stock-days it left out filled the way its policy
heads were charged).
"""

from __future__ import annotations

import argparse
import io
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from stable_finance.dataset.datasets.market1t.spec import parse_hub
from stable_finance.dataset.datasets.wrds_costs.spec import (
    BP,
    COLUMNS,
    COSTS_HUB,
    EFQ_CAP,
    FIRST_YEAR,
    LAST_YEAR,
    charged_efq,
    raw_ratio,
    year_file,
)

WRDS_HOST = "wrds-pgdata.wharton.upenn.edu"

#: WRDS Intraday Indicators column -> the extract's name. The ``..._percent_...``
#: columns are FRACTIONS of the mid, despite the name.
WRDS_COLUMNS = {
    "quotedspread_dollar_tw": "quoted_c", "quotedspread_percent_tw": "quoted_pct",
    "effectivespread_dollar_dw": "eff_c_dw", "effectivespread_percent_dw": "eff_pct_dw",
    "effectivespread_percent_ave": "eff_pct_ave", "percentrealizedspread_lr_dw": "real_pct_dw",
    "percentpriceimpact_lr_dw": "impact_pct_dw", "price_high_m": "high", "price_low_m": "low",
    "vw_price_m": "vwap", "cprc": "close", "total_dollar_m": "dollars",
    "total_n_trades_m": "trades", "n_oddlot_trade": "odd_trades",
    "bestbiddepth_dollar_tw": "depth_bid", "bestofrdepth_dollar_tw": "depth_ask",
}


# ── pull ─────────────────────────────────────────────────────────────────────

def connect():
    """A read-only connection to WRDS's Postgres, the user and password from ``~/.pgpass``."""
    import psycopg2

    pgpass = Path(os.environ.get("PGPASSFILE", Path.home() / ".pgpass"))
    line = next((x for x in pgpass.read_text().splitlines() if x.startswith(WRDS_HOST + ":")), None)
    if line is None:
        raise RuntimeError(f"{pgpass} has no line for {WRDS_HOST}")
    user = line.split(":", 4)[3]
    return psycopg2.connect(host=WRDS_HOST, port=9737, dbname="wrds", user=user,
                            sslmode="require", connect_timeout=75,
                            options="-c default_transaction_read_only=on "
                                    "-c statement_timeout=3600000")


def symbol_days(raw, universe=None):
    """WRDS rows (``date``, ``sym_root``, ``sym_suffix``, WRDS columns) -> the extract's rows.

    ``raw`` is a DataFrame as read from ``taqmsec.wrds_iid_YYYY``. See the
    module doc for the ticker and the universe.
    """
    import pandas as pd

    d = raw.rename(columns=WRDS_COLUMNS)
    d["date"] = d["date"].astype(str).str[:10]
    suffix, root = d.pop("sym_suffix").fillna(""), d.pop("sym_root")
    d["ticker"] = root + suffix.map(lambda s: f".{s}" if s else "")
    if universe is not None:
        plain = d[suffix != ""].assign(ticker=(root + suffix)[suffix != ""])
        # A symbol of its own with that name comes first.
        d = pd.concat([d, plain]).drop_duplicates(["date", "ticker"])
        universe = universe.assign(date=universe["date"].astype(str),
                                   ticker=universe["ticker"].astype(str))
        d = universe.merge(d, on=["date", "ticker"], how="left")
    else:
        d = d.drop_duplicates(["date", "ticker"])
        d = d[["date", "ticker", *[c for c in d.columns if c not in ("date", "ticker")]]]
    for name in WRDS_COLUMNS.values():
        d[name] = d[name].astype("float32")
    return d.reset_index(drop=True)


def pull_year(year: int, out: str | Path, universe=None, *, connection=connect) -> str:
    """Write ``<out>/spreads_<year>.parquet`` from WRDS; skipped if it is there."""
    import pandas as pd

    dst = Path(out) / f"spreads_{year}.parquet"
    if dst.exists():
        return f"{year}: there"
    buf = io.BytesIO()
    query = (f"copy (select date, sym_root, sym_suffix, {', '.join(WRDS_COLUMNS)} "
             f"from taqmsec.wrds_iid_{int(year)}) to stdout with csv header")
    with connection() as con, con.cursor() as cur:
        cur.copy_expert(query, buf)
    buf.seek(0)
    raw = pd.read_csv(buf, dtype={"sym_root": str, "sym_suffix": str},
                      keep_default_na=False, na_values=[""])
    n = len(raw)
    d = symbol_days(raw, universe)
    hit = d["quoted_pct"].notna().mean()
    tmp = dst.with_name(f"tmp_{dst.name}")
    d.to_parquet(tmp, compression="zstd", index=False)
    tmp.rename(dst)
    return f"{year}: {n:,} symbol-days at WRDS; {len(d):,} kept, {hit:.1%} with a quoted spread"


# ── table ────────────────────────────────────────────────────────────────────

def cost_table(extract, *, cap: float | None = EFQ_CAP, fill="median"):
    """The published columns from an extract's ``date``, ``ticker``, ``quoted_pct``, ``eff_pct_dw``."""
    import pandas as pd

    d = extract[["date", "ticker", "quoted_pct", "eff_pct_dw"]]
    d = d[d["quoted_pct"].notna() | d["eff_pct_dw"].notna()]
    d = d.assign(date=d["date"].astype(str), ticker=d["ticker"].astype(str))
    d = d.sort_values(["date", "ticker"], kind="stable").reset_index(drop=True)
    if d.duplicated(["date", "ticker"]).any():
        raise ValueError("the extract has a stock-day twice")
    quoted = d["quoted_pct"].to_numpy(np.float32)
    effective = d["eff_pct_dw"].to_numpy(np.float32)
    ratio = raw_ratio(quoted, effective)
    efq, filled = charged_efq(d["date"].to_numpy(), ratio, cap=cap, fill=fill)
    quoted_bp = (quoted.astype(np.float64) * BP).astype(np.float32)
    table = pd.DataFrame({
        "date": d["date"], "ticker": d["ticker"],
        "quoted_bp": quoted_bp,
        "effective_bp": (effective.astype(np.float64) * BP).astype(np.float32),
        "efq_raw": ratio, "efq": efq, "efq_filled": filled,
        "cost_bp": (efq.astype(np.float64) * quoted_bp.astype(np.float64)).astype(np.float32),
    })
    return table[list(COLUMNS)]


def build_year(year: int, extract: str | Path, out: str | Path) -> dict:
    """Write ``<out>/data/costs_<year>.parquet`` from ``<extract>/spreads_<year>.parquet``."""
    import pandas as pd

    source = pd.read_parquet(Path(extract) / f"spreads_{year}.parquet",
                             columns=["date", "ticker", "quoted_pct", "eff_pct_dw"])
    table = cost_table(source)
    if not table["date"].str.startswith(str(year)).all():
        raise ValueError(f"spreads_{year}.parquet has days outside {year}")
    dst = year_file(out, year)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"tmp_{dst.name}")
    table.to_parquet(tmp, compression="zstd", index=False)
    tmp.rename(dst)
    ratio = table["efq_raw"]
    return {"year": year, "universe_rows": len(source), "rows": len(table),
            "days": int(table["date"].nunique()), "tickers": int(table["ticker"].nunique()),
            "usable": int(ratio.notna().sum()), "filled": int(table["efq_filled"].sum()),
            "over_cap": int((ratio > EFQ_CAP).sum()),
            "efq_median": float(ratio.median()), "efq_mean": float(table["efq"].mean()),
            "bytes": dst.stat().st_size}


CARD = """---
license: other
license_name: wrds-derived-restricted
pretty_name: Stock-day trading costs from WRDS Intraday Indicators
tags:
- finance
- transaction-costs
- market-microstructure
configs:
- config_name: default
  data_files: data/costs_*.parquet
---

# Stock-day trading costs (WRDS Intraday Indicators), {first}-{last}

**Restricted.** Derived from WRDS Intraday Indicators (`taqmsec.wrds_iid_YYYY`, computed by
WRDS from millisecond TAQ), which is licensed data. This table is shared privately with named
collaborators for their research only. Do not redistribute it or make any copy public.

One row per US stock-day: what a round trip in that stock cost that day, as the quoted and
effective spread in basis points and their ratio, the EFQ (effective over quoted). One file
per year, `data/costs_YYYY.parquet`.

## Columns

| column | type | definition |
|---|---|---|
| `date` | str | trading day, `YYYY-MM-DD` |
| `ticker` | str | symbol that day: class shares dotted (`BRK.B`), Nasdaq classes as one word (`CMCSA`) |
| `quoted_bp` | float32 | quoted spread (ask - bid) / mid, time-weighted over the regular session, bp (WRDS `quotedspread_percent_tw` x 10,000). The whole spread. |
| `effective_bp` | float32 | effective spread 2 \\|price - mid\\| / mid at each trade, dollar-weighted over the session's trades, bp (WRDS `effectivespread_percent_dw` x 10,000) |
| `efq_raw` | float32 | effective / quoted (float32), NaN unless 0 < quoted < 50% of mid and effective > 0. Not clipped. |
| `efq` | float32 | the EFQ charged: `efq_raw` clipped to [0, 2]; where `efq_raw` is NaN, that day's median of the clipped values over the rows with a usable ratio |
| `efq_filled` | bool | True where `efq` is the day's median, not the row's own ratio |
| `cost_bp` | float32 | ROUND-TRIP cost in bp of the price, `efq x quoted_bp`; one way is half. NaN where `quoted_bp` is. |

The spreads are session averages, so `cost_bp` is that stock-day's average cost, not the cost at
any one moment. To charge a trade without quotes (bar data), pay `cost_bp / 2` bp of the
notional on each side. With quotes, multiply the quoted spread at the decision by `efq`.

A stock-day missing from the table (not in the universe, or no quote at WRDS) has no row; the
reference loader charges it the day's median `efq` and treats its bp cost as unknown.

## Universe

NYSE, AMEX and Nasdaq common stock with a previous close of at least $5 (from CRSP: share type NS,
EQTY / COM, US-incorporated, issuer CORP or ACOR), matched to WRDS on the day and the ticker.
{stats}

So REITs and companies incorporated outside the US are NOT in the table (SPG, PLD, EQIX, O; ACN,
MDT, CB, LIN, SLB, ...). Against the point-in-time S&P 500 (the Alpaca store, 2016-2024) that is
the main gap: 86-89% of its stock-days have a row. Early-year names the Alpaca store keeps under a
later name (BKNG for PCLN in 2016) do not match either.

## Rebuilding

With WRDS access, the library `stable-finance` (galilai-group/stable-finance) rebuilds it:
`src/stable_finance/dataset/datasets/wrds_costs/build.py`:

```bash
uv sync --extra wrds --extra hf
sf-wrds-costs-build pull  --out /data/wrds_iid --universe universe.parquet   # raw extract, stays local
sf-wrds-costs-build table --extract /data/wrds_iid --out /data/wrds_costs   # this table
sf-wrds-costs-audit --root /data/wrds_costs
```

and reads it with `stable_finance.dataset.datasets.wrds_costs.CostTable` (rules `cap` and `fill`
are options; the defaults reproduce `efq`).
"""


def write_card(out: str | Path, summaries: list[dict]) -> Path:
    if summaries:
        rows = sum(s["rows"] for s in summaries)
        usable = sum(s["usable"] for s in summaries)
        filled = sum(s["filled"] for s in summaries)
        over = sum(s["over_cap"] for s in summaries)
        stats = (f"{rows:,} stock-days over {len(summaries)} years; {usable / rows:.2%} with a "
                 f"usable ratio, {filled / rows:.2%} filled with the day's median, "
                 f"{over / max(usable, 1):.2%} of usable ratios over 2.")
        first, last = min(s["year"] for s in summaries), max(s["year"] for s in summaries)
    else:
        stats, first, last = "", FIRST_YEAR, LAST_YEAR
    path = Path(out) / "README.md"
    path.write_text(CARD.format(first=first, last=last, stats=stats))
    return path


# ── publish ──────────────────────────────────────────────────────────────────

def publish(root: str | Path, repo_id: str, *, api=None) -> dict:
    """Upload ``root``'s table and card to a PRIVATE Hub dataset, and confirm it is private."""
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    root = Path(root)
    if not (root / "README.md").is_file() or not list(root.glob("data/costs_*.parquet")):
        raise FileNotFoundError(f"{root}: no README.md or data/costs_*.parquet to publish")
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo_id, repo_type="dataset").private:
        raise RuntimeError(f"{repo_id} exists and is PUBLIC; refusing to upload restricted data")
    api.upload_folder(folder_path=str(root), repo_id=repo_id, repo_type="dataset",
                      allow_patterns=["README.md", "data/costs_*.parquet"],
                      commit_message="Stock-day trading costs from WRDS Intraday Indicators")
    info = api.repo_info(repo_id, repo_type="dataset", files_metadata=True)
    if not info.private:
        raise RuntimeError(f"{repo_id} is not private after the upload")
    return {"repo": repo_id, "private": info.private,
            "files": {s.rfilename: s.size for s in info.siblings}}


# ── command line ─────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sf-wrds-costs-build", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pull", help="WRDS -> raw extract spreads_YYYY.parquet (stays local)")
    p.add_argument("--out", required=True)
    p.add_argument("--universe", default=None, help="parquet of date, ticker to keep")
    p.add_argument("--years", type=int, nargs=2, default=[FIRST_YEAR, LAST_YEAR])
    p.add_argument("--threads", type=int, default=3)
    t = sub.add_parser("table", help="extract -> data/costs_YYYY.parquet and README.md")
    t.add_argument("--extract", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--years", type=int, nargs=2, default=[FIRST_YEAR, LAST_YEAR])
    u = sub.add_parser("publish", help="upload to a PRIVATE Hub dataset")
    u.add_argument("--root", required=True)
    u.add_argument("--repo", default=parse_hub(COSTS_HUB)[1])
    args = ap.parse_args(argv)
    years = range(args.years[0], args.years[1] + 1) if hasattr(args, "years") else ()

    if args.command == "pull":
        import pandas as pd
        Path(args.out).mkdir(parents=True, exist_ok=True)
        universe = None
        if args.universe:
            universe = pd.read_parquet(args.universe)
            universe["date"] = universe["date"].astype(str)
        jobs = [(y, None if universe is None else
                 universe[universe["date"].str[:4] == str(y)].reset_index(drop=True))
                for y in years]
        with ThreadPoolExecutor(args.threads) as pool:
            for line in pool.map(lambda job: pull_year(job[0], args.out, job[1]), jobs):
                print(line, flush=True)
    elif args.command == "table":
        summaries = []
        for y in years:
            s = build_year(y, args.extract, args.out)
            summaries.append(s)
            print(f"{y}: {s['rows']:,} of {s['universe_rows']:,} stock-days, "
                  f"{s['filled']:,} filled, {s['over_cap']:,} over {EFQ_CAP:g}, "
                  f"efq median {s['efq_median']:.3f}", flush=True)
        print(write_card(args.out, summaries))
    else:
        result = publish(args.root, args.repo)
        print(f"{result['repo']}: private={result['private']}")
        for name, size in sorted(result["files"].items()):
            print(f"  {name}  {size:,} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
