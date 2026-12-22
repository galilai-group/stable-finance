"""The stock-day cost table: its rules, the reader, the build from an extract, the audit, the bp cost."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pytest

from stable_finance.dataset.datasets.market1t.spec import EASTERN_TIME
from stable_finance.dataset.datasets.wrds_costs import (
    COLUMNS,
    COSTS_HUB,
    CostTable,
    charged_efq,
    decision_dates,
    default_root,
    raw_ratio,
    with_stock_day_cost,
)
from stable_finance.dataset.datasets.wrds_costs.audit import audit
from stable_finance.dataset.datasets.wrds_costs.build import (
    WRDS_COLUMNS,
    build_year,
    cost_table,
    publish,
    symbol_days,
)
from stable_finance.dataset.market import MarketData
from stable_finance.evaluation.backtest import run_backtest
from stable_finance.evaluation.config import DEFAULT_BACKTEST
from stable_finance.evaluation.portfolio.contract import PortfolioWeights
from stable_finance.evaluation.returns.contract import ForwardReturns

pd = pytest.importorskip("pandas")
pytest.importorskip("pyarrow")

#: An extract: two days. On 03-01 AAA is ordinary, BBB over the clip, CCC has
#: no effective spread, DDD a quote of 60% (not usable); on 03-04 EEE alone.
EXTRACT = pd.DataFrame({
    "date": ["2024-03-01"] * 4 + ["2024-03-04"],
    "ticker": ["BBB", "AAA", "CCC", "DDD", "EEE"],
    "quoted_pct": np.array([0.0010, 0.0020, 0.0030, 0.60, 0.0040], np.float32),
    "eff_pct_dw": np.array([0.0035, 0.0010, np.nan, 0.30, 0.0020], np.float32),
})


def _store(tmp_path):
    (tmp_path / "x").mkdir()
    EXTRACT.to_parquet(tmp_path / "x" / "spreads_2024.parquet")
    build_year(2024, tmp_path / "x", tmp_path / "t")
    return tmp_path / "t"


def test_ratio_is_defined_only_for_a_usable_quote_and_trade():
    r = raw_ratio(EXTRACT.quoted_pct, EXTRACT.eff_pct_dw)
    assert r.dtype == np.float32
    np.testing.assert_array_equal(np.isfinite(r), [True, True, False, False, True])
    assert r[0] == np.float32(0.0035) / np.float32(0.0010)


def test_default_rules_clip_at_two_and_fill_with_the_days_median():
    r = raw_ratio(EXTRACT.quoted_pct, EXTRACT.eff_pct_dw)
    efq, filled = charged_efq(EXTRACT.date, r)
    assert efq[0] == 2.0                                   # 3.5 clipped
    assert efq[1] == np.float32(0.5)
    median = np.median(np.array([2.0, 0.5], np.float32))   # that day's usable rows, clipped
    assert efq[2] == efq[3] == median
    np.testing.assert_array_equal(filled, [False, False, True, True, False])
    assert efq[4] == np.float32(0.5)


def test_rules_are_options():
    r = raw_ratio(EXTRACT.quoted_pct, EXTRACT.eff_pct_dw)
    unclipped, _ = charged_efq(EXTRACT.date, r, cap=None)
    assert unclipped[0] == r[0] and unclipped[2] == np.median(r[:2])
    fixed, _ = charged_efq(EXTRACT.date, r, fill=1.0)
    assert fixed[2] == fixed[3] == 1.0
    left, _ = charged_efq(EXTRACT.date, r, fill=None)
    assert np.isnan(left[2]) and np.isnan(left[3])
    with pytest.raises(ValueError):
        charged_efq(EXTRACT.date, r, fill="mean")
    with pytest.raises(ValueError):
        charged_efq(EXTRACT.date, r, cap=0)


def test_table_columns_and_cost_in_bp():
    t = cost_table(EXTRACT)
    assert tuple(t.columns) == COLUMNS
    assert list(t.ticker[:4]) == ["AAA", "BBB", "CCC", "DDD"]          # sorted by day, ticker
    row = t.set_index("ticker").loc["AAA"]
    assert row.quoted_bp == pytest.approx(20.0) and row.effective_bp == pytest.approx(10.0)
    assert row.cost_bp == pytest.approx(10.0)                         # 0.5 x 20 bp, round trip
    ccc = t.set_index("ticker").loc["CCC"]
    assert ccc.efq_filled and np.isnan(ccc.efq_raw) and np.isnan(ccc.effective_bp)
    assert ccc.cost_bp == pytest.approx(ccc.efq * 30.0, rel=1e-6)


def test_reader_matches_the_stored_efq_and_fills_unlisted_names(tmp_path):
    table = CostTable([2024], _store(tmp_path))
    efq, own = table.efq("2024-03-01", ["CCC", "AAA", "ZZZ", "BBB"])
    median = np.median(np.array([2.0, 0.5], np.float32))
    np.testing.assert_array_equal(efq, np.array([median, 0.5, median, 2.0], np.float32))
    np.testing.assert_array_equal(own, [False, True, False, True])
    bp = table.cost_bp("2024-03-01", ["AAA", "ZZZ"])
    assert bp[0] == pytest.approx(10.0) and np.isnan(bp[1])            # unknown spread: NaN
    with pytest.raises(KeyError):
        table.efq("2024-03-02", ["AAA"])                               # no rows that day
    loose = CostTable([2024], tmp_path / "t", cap=None, fill=1.0)
    assert loose.efq("2024-03-01", ["BBB", "ZZZ"])[0] == pytest.approx([3.5, 1.0])


def test_decisions_are_dated_in_new_york():
    late = int(dt.datetime(2024, 3, 1, 19, 30, tzinfo=EASTERN_TIME).timestamp())  # 00:30 UTC on 03-02
    assert list(decision_dates([late])) == ["2024-03-01"]


def test_bp_cost_is_what_a_round_trip_pays_in_the_backtest(tmp_path):
    table = CostTable([2024], _store(tmp_path))
    ten = int(dt.datetime(2024, 3, 1, 10, 0, tzinfo=EASTERN_TIME).timestamp())
    decisions = np.array([ten, ten + 900])
    assets = np.array(["AAA", "BBB"])
    market = with_stock_day_cost(MarketData.empty(decisions, assets), table)
    assert market.estimated == {"half_spread"}
    np.testing.assert_allclose(market.get("half_spread"), [[5e-4, 1e-3]] * 2, rtol=1e-6)
    # In at the first decision, out at the second: AAA's round trip pays 10 bp.
    weights = PortfolioWeights(np.array([[[1.0], [0.0]], [[0.0], [0.0]]]), decisions, assets,
                               np.array([900]))
    realized = ForwardReturns(np.zeros((2, 2, 1)), decisions, assets, np.array([900]))
    config = DEFAULT_BACKTEST.replace(cost_model="cross")
    report = run_backtest(weights, realized, market=market, config=config, with_series=True)
    assert np.nansum(report.series.cost) == pytest.approx(10e-4, rel=1e-6)


def test_audit_passes_a_built_table_and_catches_a_bad_one(tmp_path):
    root = _store(tmp_path)
    assert audit(root, log=lambda *a: None) == {2024: []}
    path = root / "data" / "costs_2024.parquet"
    t = pd.read_parquet(path)
    t.loc[0, "efq"] = np.float32(0.9)
    t.to_parquet(path, index=False)
    assert audit(root, log=lambda *a: None)[2024]


def test_extract_tickers_and_universe_match():
    raw = pd.DataFrame({"date": ["2024-03-01"] * 3, "sym_root": ["BRK", "CMCS", "AAA"],
                        "sym_suffix": ["B", "A", None]})
    for column in WRDS_COLUMNS:
        raw[column] = [0.001, 0.002, 0.003]
    assert sorted(symbol_days(raw).ticker) == ["AAA", "BRK.B", "CMCS.A"]
    universe = pd.DataFrame({"date": ["2024-03-01"] * 3, "ticker": ["BRK.B", "CMCSA", "MISSING"]})
    kept = symbol_days(raw, universe).set_index("ticker")
    assert kept.loc["CMCSA", "quoted_pct"] == pytest.approx(0.002)
    assert np.isnan(kept.loc["MISSING", "quoted_pct"])


class FakeApi:
    def __init__(self, private):
        self.private, self.uploaded = private, False

    def create_repo(self, repo_id, repo_type, private, exist_ok):
        assert private is True

    def repo_info(self, repo_id, repo_type, files_metadata=False):
        class Info:
            pass
        info = Info()
        info.private, info.siblings = self.private, []
        return info

    def upload_folder(self, **kwargs):
        self.uploaded = True


def test_publish_refuses_a_public_repo(tmp_path):
    root = _store(tmp_path)
    (root / "README.md").write_text("card")
    public = FakeApi(private=False)
    with pytest.raises(RuntimeError):
        publish(root, "someone/costs", api=public)
    assert not public.uploaded
    private = FakeApi(private=True)
    assert publish(root, "someone/costs", api=private)["private"] is True and private.uploaded


def test_default_root(monkeypatch):
    monkeypatch.delenv("WRDS_COSTS_DIR", raising=False)
    assert default_root() == COSTS_HUB
    monkeypatch.setenv("WRDS_COSTS_DIR", "/data/costs")
    assert default_root() == "/data/costs"
