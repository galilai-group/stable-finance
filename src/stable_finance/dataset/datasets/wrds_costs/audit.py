"""Check a cost table on disk: its columns, and that every derived column follows its rule.

    sf-wrds-costs-audit --root /data/wrds_costs [--years 2009 2024]

For each ``data/costs_YYYY.parquet``: the columns and their types are
:data:`~stable_finance.dataset.datasets.wrds_costs.spec.COLUMNS`; no
stock-day appears twice and every day is in the file's year; ``quoted_bp``
and ``effective_bp`` are non-negative; ``efq_raw`` is NaN exactly where the
ratio is not usable and otherwise ``effective_bp / quoted_bp`` (to float32
rounding); ``efq`` and ``efq_filled`` are the default rules applied to
``efq_raw``, exactly; ``cost_bp`` is ``efq x quoted_bp`` (to float32
rounding). Prints a line per year with the counts the card quotes; exits 1 if
any check fails.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np

from stable_finance.dataset.datasets.wrds_costs.spec import (
    BP,
    COLUMNS,
    EFQ_CAP,
    charged_efq,
    usable,
    year_file,
)

DTYPES = {"date": "str", "ticker": "str", "quoted_bp": "float32", "effective_bp": "float32",
          "efq_raw": "float32", "efq": "float32", "efq_filled": "bool", "cost_bp": "float32"}


def _close(a, b, rtol=1e-5) -> np.ndarray:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    both = np.isnan(a) & np.isnan(b)
    return both | (np.abs(a - b) <= rtol * np.maximum(np.abs(a), np.abs(b)) + 1e-12)


def audit_year(path: str | Path, year: int) -> tuple[list[str], dict]:
    """``(problems, counts)`` for one year's file."""
    import pandas as pd

    t = pd.read_parquet(path)
    problems: list[str] = []
    if tuple(t.columns) != COLUMNS:
        return [f"columns {tuple(t.columns)}, expected {COLUMNS}"], {}
    for name, kind in DTYPES.items():
        dtype = t[name].dtype
        ok = (pd.api.types.is_string_dtype(dtype) if kind == "str"
              else str(dtype) == kind)
        if not ok:
            problems.append(f"{name} is {dtype}, expected {kind}")
    date = t["date"].astype(str)
    if t.duplicated(["date", "ticker"]).any():
        problems.append(f"{int(t.duplicated(['date', 'ticker']).sum())} stock-days twice")
    if not date.str.startswith(str(year)).all():
        problems.append(f"days outside {year}")
    quoted = t["quoted_bp"].to_numpy(np.float64)
    effective = t["effective_bp"].to_numpy(np.float64)
    if (quoted < 0).any() or (effective < 0).any():
        problems.append("a negative spread")
    raw = t["efq_raw"].to_numpy(np.float32)
    should = usable(quoted / BP, effective / BP)
    if (np.isfinite(raw) != should).any():
        problems.append(f"efq_raw defined on {int(np.isfinite(raw).sum())} rows, "
                        f"usable {int(should.sum())}")
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(should, effective / quoted, np.nan)
    if not _close(np.where(should, raw, np.nan), ratio).all():
        problems.append("efq_raw is not effective_bp / quoted_bp")
    efq, filled = charged_efq(date.to_numpy(), raw)
    if not np.array_equal(efq, t["efq"].to_numpy(np.float32), equal_nan=True):
        problems.append("efq is not the default rules applied to efq_raw")
    if not np.array_equal(filled, t["efq_filled"].to_numpy(bool)):
        problems.append("efq_filled is not where efq_raw is NaN")
    if not _close(t["cost_bp"], efq.astype(np.float64) * quoted).all():
        problems.append("cost_bp is not efq x quoted_bp")
    counts = {"rows": len(t), "days": int(date.nunique()), "tickers": int(t["ticker"].nunique()),
              "usable": int(should.sum()), "filled": int(filled.sum()),
              "over_cap": int((raw > EFQ_CAP).sum()),
              "median_cost_bp": float(np.nanmedian(t["cost_bp"]))}
    return problems, counts


def audit(root: str | Path, years=None, *, log: Callable[..., None] = print) -> dict[int, list[str]]:
    """``{year: problems}`` over the years given (default: every file under ``root``)."""
    root = Path(root)
    if years is None:
        years = sorted(int(p.stem.split("_")[1]) for p in root.glob("data/costs_*.parquet"))
    out: dict[int, list[str]] = {}
    for year in years:
        path = year_file(root, year)
        if not path.is_file():
            out[year] = [f"{path} is missing"]
        else:
            out[year], c = audit_year(path, year)
            if c:
                log(f"{year}: {c['rows']:,} stock-days, {c['days']} days, {c['tickers']:,} tickers; "
                    f"usable {c['usable'] / c['rows']:.2%}, filled {c['filled'] / c['rows']:.2%}, "
                    f"over {EFQ_CAP:g} {c['over_cap'] / max(c['usable'], 1):.2%}; "
                    f"median cost {c['median_cost_bp']:.1f} bp")
        for problem in out[year]:
            log(f"  {year}: {problem}")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="sf-wrds-costs-audit", description=__doc__.split("\n")[0])
    ap.add_argument("--root", required=True)
    ap.add_argument("--years", type=int, nargs=2, default=None)
    args = ap.parse_args(argv)
    years = None if args.years is None else range(args.years[0], args.years[1] + 1)
    result = audit(args.root, years)
    bad = {y: p for y, p in result.items() if p}
    print("all checks passed" if not bad else f"problems in {sorted(bad)}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
