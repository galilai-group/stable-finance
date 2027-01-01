"""The vectorized view reads against the scans and joins they replace."""

import numpy as np
import pytest
from helpers import market1t_features

from stable_finance.dataset.datasets.market1t import MARKET_SCHEMA
from stable_finance.dataset.datasets.market1t.views import (
    MarketPanel,
    PanelCache,
    PanelObservation,
    ViewMetadata,
    prior_vwaps,
    sparse_to_dense_grid,
)

VWAP = MARKET_SCHEMA.role_index("vwap")
COUNT = MARKET_SCHEMA.columns.index("n")


class _Recorder:
    """A grid that remembers which slices were read."""

    def __init__(self, array):
        self.array, self.keys = array, []

    def __getitem__(self, key):
        self.keys.append(key)
        return self.array[key]


@pytest.fixture
def grid():
    rng = np.random.default_rng(3)
    out = np.stack([market1t_features(rng, 8_000, 20.0 + k).T for k in range(5)])
    out[1, COUNT, 100:] = 0  # trades only in the first rows, beyond the look-back
    out[2, COUNT] = 0  # never trades
    return out


def _last_trade(grid, k, row):
    ok = np.isfinite(grid[k, VWAP, :row]) & (grid[k, COUNT, :row] > 0)
    return grid[k, VWAP, np.flatnonzero(ok)[-1]] if ok.any() else np.nan


def test_prior_vwaps_reads_two_channels_and_only_the_gap_after_an_anchor(grid):
    idx, anchors = np.array([0, 1, 2, 4]), np.array([3_600, 7_200])
    known = np.array([[_last_trade(grid, k, r) for r in anchors] for k in range(5)])
    for row in (7_200, 7_337):
        expected = [_last_trade(grid, k, row) for k in idx]
        full, gap = _Recorder(grid), _Recorder(grid)
        np.testing.assert_array_equal(prior_vwaps(full, idx, row), expected)
        assert {key[1] for key in full.keys} == {COUNT, VWAP}
        got = prior_vwaps(gap, idx, row, precomputed=known, anchors_row=anchors)
        np.testing.assert_array_equal(got, expected)
        assert all(key[2] == slice(7_200, row) for key in gap.keys)
    assert not np.isnan(expected[1]) and np.isnan(expected[2])


def test_prior_vwaps_without_a_grid_answers_only_on_an_anchor(grid):
    known, anchors = np.full((5, 1), 7.0), np.array([3_600])
    at = {"precomputed": known, "anchors_row": anchors}
    np.testing.assert_array_equal(prior_vwaps(None, [0], 3_600, **at), [7.0])
    with pytest.raises(ValueError, match="needs the grid"):
        prior_vwaps(None, [0], 3_601, **at)


def test_sparse_to_dense_grid_uses_int64_timestamps():
    ts = np.array([1_700_000_001, 1_700_000_003], dtype=np.int64)
    feats = np.ones((2, 9), dtype=np.float32)
    res = sparse_to_dense_grid(
        ts_sec=ts,
        features=feats,
        ts_open_sec=1_700_000_001,
        ts_close_sec=1_700_000_010,
        ffill_indices=MARKET_SCHEMA.forward_fill_indices,
        zerofill_indices=MARKET_SCHEMA.zero_fill_indices,
    )
    assert res is not None
    canonical, _ = res
    assert canonical.dtype == np.int64


def test_panel_cache_single_float32_conversion_and_vectorized_align(tmp_path):
    cache = PanelCache(tmp_path)
    key = {"hash": "test-panel-key", "model": "test", "v": 1}
    rng = np.random.default_rng(42)
    obs = []
    for d in ("2023-01-03", "2023-01-04"):
        for a in (300, 600):
            for t in ("AAA", "BBB", "CCC"):
                obs.append(
                    PanelObservation(
                        date=d,
                        ticker=t,
                        anchor=a,
                        view=rng.normal(size=(9, 8)).astype(np.float32),
                        metadata=ViewMetadata(
                            start_seconds=0.0,
                            end_seconds=8.0,
                            aggregation_seconds=1.0,
                            normalization_means=np.zeros(4, dtype=np.float64),
                            normalization_scales=np.ones(4, dtype=np.float64),
                        ),
                        target=np.array([0.1], dtype=np.float64),
                        raw_target=np.array([0.001], dtype=np.float64),
                        quote=np.array([10.0, 10.1, 100.0, 100.0], dtype=np.float64),
                    )
                )
    stacked = np.stack([o.view for o in obs])
    cache.build("2023-01", key, [(stacked, obs)])
    batches = list(cache.iter_batches("2023-01", key, batch_size=5))
    assert sum(len(b[1]) for b in batches) == len(obs)
    for batch_arr, batch_obs in batches:
        assert batch_arr.dtype == np.float32
        for k, item in enumerate(batch_obs):
            # View shares memory directly with the batch buffer (single float16 -> float32 cast).
            assert np.shares_memory(item.view, batch_arr)
            np.testing.assert_array_equal(item.view, batch_arr[k])

    cached = cache.load("2023-01", key)
    panel = MarketPanel(
        dates=cached.dates,
        anchors=cached.anchors,
        tickers=cached.tickers,
        quotes=cached.quotes,
        raw_targets=cached.raw_targets,
        month="2023-01",
    )
    idx = panel.align(
        ["2023-01-04", "2023-01-03", "2023-01-03", "2023-01-99"],
        [600, 300, 999, 300],
        ["BBB", "CCC", "AAA", "AAA"],
    )
    assert idx.tolist() == [10, 2, -1, -1]
    assert panel.align([], [], []).tolist() == []

    perm = np.array([3, 0, 2, 1])
    shuffled = panel.align(
        panel.dates[perm], panel.anchors[perm], panel.tickers[perm]
    )
    np.testing.assert_array_equal(shuffled, perm)

    for _ in range(5):
        np.testing.assert_array_equal(
            panel.align(
                ["2023-01-04", "2023-01-03", "2023-01-03", "2023-01-99"],
                [600, 300, 999, 300],
                ["BBB", "CCC", "AAA", "AAA"],
            ),
            [10, 2, -1, -1],
        )
    assert hasattr(panel, "_align_index_cache")


def test_align_refuses_duplicate_row_keys():
    panel = MarketPanel(
        dates=np.array(["2023-01-03", "2023-01-03"]),
        anchors=np.array([300, 300], dtype=np.int64),
        tickers=np.array(["AAA", "AAA"]),
        quotes=None,
        raw_targets=np.zeros((2, 1)),
        month="2023-01",
    )
    with pytest.raises(RuntimeError, match="duplicate row keys"):
        panel.align(["2023-01-03"], [300], ["AAA"])
