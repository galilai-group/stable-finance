"""WRDS costs: what each US stock-day cost to trade, from WRDS Intraday Indicators.

``spec``   the table (quoted and effective spread in bp, their ratio the EFQ,
           and the round-trip cost in bp), its rules (the clip and the day's
           median fill, as options) and its reader, :class:`CostTable`
``build``  the rebuild from WRDS for anyone with access, and the private
           upload (``sf-wrds-costs-build pull | table | publish``)
``audit``  the check of a table on disk (``sf-wrds-costs-audit``)

The root defaults to ``$WRDS_COSTS_DIR``, else the private Hub store
(:data:`COSTS_HUB`). With quotes, charge the measured EFQ::

    table = CostTable([2023])
    report = run_backtest(forecast, realized, market=market,
                          efq=table.on_grid("efq", market.decisions, market.assets))

Without quotes (Alpaca bars), charge the cost in basis points::

    market = with_stock_day_cost(market, CostTable([2023]))
    report = run_backtest(forecast, realized, market=market,
                          config=DEFAULT_BACKTEST.replace(cost_model="cross"))
"""

from stable_finance.dataset.datasets.wrds_costs.spec import (
    COLUMNS,
    COSTS_HUB,
    EFQ_CAP,
    CostTable,
    charged_efq,
    decision_dates,
    default_root,
    load_year,
    raw_ratio,
    with_stock_day_cost,
)

__all__ = [
    "COLUMNS",
    "COSTS_HUB",
    "EFQ_CAP",
    "CostTable",
    "charged_efq",
    "decision_dates",
    "default_root",
    "load_year",
    "raw_ratio",
    "with_stock_day_cost",
]
