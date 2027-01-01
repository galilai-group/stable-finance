"""Asset columns: every encoding gives the same series, and a missing one is refused.

pandas and pyarrow are optional here, so each case imports what it encodes with.
"""

import numpy as np
import pytest

from stable_finance import evaluation_inputs
from stable_finance.dataset import FeatureSchema

T0 = 1_700_000_000
SCHEMA = FeatureSchema.univariate("px")
NAMES = ["B", "A", "B", "C", "A", "C"]


def _pd():
    return pytest.importorskip("pandas")


def _pa():
    return pytest.importorskip("pyarrow")


def _dictionary(codes, names):
    return _pa().DictionaryArray.from_arrays(codes, names)


def _two_chunks():
    halves = (NAMES[:3], NAMES[3:])
    return _pa().chunked_array([_pa().array(h).dictionary_encode() for h in halves])


def _inputs(asset):
    n = len(asset)
    frame = {
        "timestamp": T0 + 60 * np.arange(n),
        "px": 10.0 + np.arange(n),
        "ticker": asset,
    }
    return evaluation_inputs(frame, SCHEMA, [T0 + 30, T0 + 90], [60])[0]


SAME = {
    "categorical": lambda: _pd().Categorical(NAMES, ["C", "unused", "B", "A"]),
    "categorical-series": lambda: _pd().Series(NAMES, dtype="category"),
    "arrow": lambda: _pa().array(NAMES),
    "arrow-chunked-dictionary": _two_chunks,
    "arrow-repeated-name": lambda: _dictionary(
        [0, 1, 2, 3, 1, 3], ["B", "A", "B", "C"]
    ),
}

MISSING = {
    "object": lambda: np.array(["A", None, "B"], dtype=object),
    "float-nan": lambda: np.array([1.0, np.nan, 2.0]),
    "categorical": lambda: _pd().Categorical(["A", None, "B"]),
    "pandas-NA": lambda: _pd().Series(["A", _pd().NA, "B"], dtype="string"),
    "arrow": lambda: _pa().array(["A", None, "B"]),
    "arrow-dictionary": lambda: _dictionary([0, None, 1], ["A", "B"]),
    "arrow-null-in-vocab": lambda: _dictionary([0, 1, 2], ["A", None, "B"]),
}


@pytest.mark.parametrize("case", SAME)
def test_encoded_assets_match_plain_strings(case):
    encoded, plain = _inputs(SAME[case]()), _inputs(np.array(NAMES))
    assert encoded.assets.tolist() == plain.assets.tolist() == ["A", "B", "C"]
    np.testing.assert_array_equal(encoded.values, plain.values)


@pytest.mark.parametrize("case", MISSING)
def test_a_row_without_an_asset_is_refused(case):
    with pytest.raises(ValueError, match="null"):
        _inputs(MISSING[case]())


def test_an_empty_single_series_has_no_volatility_rather_than_crashing():
    empty = {"timestamp": np.empty(0, np.int64), "px": np.empty(0)}
    month = 86_400 * 30
    _, market = evaluation_inputs(
        empty, SCHEMA, [T0], [60], asset=None, vol_lookback=month
    )
    assert np.isnan(market["idio_vol"]).all() and market["idio_vol"].shape == (1, 1)
