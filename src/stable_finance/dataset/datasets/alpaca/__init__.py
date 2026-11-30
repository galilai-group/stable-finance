"""Alpaca: S&P 500 OHLCV bars from Alpaca's market-data API, an alternative to Market-1T.

``spec``      the schema (open, high, low, close, volume, vwap, n_trades), the
              point-in-time S&P 500 membership, the store layout and its reader
``download``  the API client and the month downloader (``sf-alpaca-download``)
``audit``     the check against Alpaca's daily closes and the repair of names
              served mis-adjusted (``sf-alpaca-audit``)

There is no mosaic or day store: a month loads as a table, and a table is
all :func:`~stable_finance.evaluation.inputs.evaluation_inputs` needs. The
root defaults to ``$ALPACA_DIR``, else the private Hub store
(:data:`ALPACA_HUB`)::

    frame = load_month("2024-03")
    decisions = decision_times("2024-03", step_seconds=300)
    realized, market = evaluation_inputs(frame, ALPACA_SCHEMA, decisions, [300, 900],
                                         spread_lookback=1800, adv_lookback=20 * 86400)
"""

from stable_finance.dataset.datasets.alpaca.spec import (
    ALPACA_HUB,
    ALPACA_SCHEMA,
    BAR_COLUMNS,
    TIMEFRAMES,
    decision_times,
    default_root,
    load_month,
    members_on,
    month_members,
    parse_constituents,
)

__all__ = [
    "ALPACA_HUB",
    "ALPACA_SCHEMA",
    "BAR_COLUMNS",
    "TIMEFRAMES",
    "decision_times",
    "default_root",
    "load_month",
    "members_on",
    "month_members",
    "parse_constituents",
]
