"""The vectorized trading-day lookup against one conversion per decision."""

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from stable_finance.dataset.datasets.wrds_costs import decision_dates
from stable_finance.dataset.datasets.wrds_costs.spec import EASTERN_TIME
from stable_finance.evaluation.inputs import calendar_dates


def test_decision_dates_match_a_conversion_per_stamp_across_dst():
    start = int(dt.datetime(2024, 3, 9, tzinfo=dt.UTC).timestamp())
    fall = int(dt.datetime(2024, 11, 2, tzinfo=dt.UTC).timestamp())
    stamps = np.r_[start : start + 3 * 86_400 : 977, fall : fall + 3 * 86_400 : 977]
    expected = [
        dt.datetime.fromtimestamp(s, EASTERN_TIME).strftime("%Y-%m-%d")
        for s in stamps.tolist()
    ]
    np.testing.assert_array_equal(decision_dates(stamps), expected)
    np.testing.assert_array_equal(
        decision_dates(stamps.astype("datetime64[s]")), expected
    )
    grid = stamps[:6].reshape(2, 3)
    assert decision_dates(grid).tolist() == np.reshape(expected[:6], (2, 3)).tolist()
    empty = np.empty((0, 2), dtype=np.int64)
    assert decision_dates(empty).shape == (0, 2)


@pytest.mark.parametrize(
    "tz",
    ["America/New_York", "Asia/Kolkata", "Asia/Kathmandu", "Australia/Adelaide", "UTC"],
)
def test_calendar_dates_handles_fractional_hour_and_dst_timezones(tz):
    start = int(dt.datetime(2024, 3, 9, tzinfo=dt.UTC).timestamp())
    stamps = np.arange(start, start + 3 * 86_400, 179)
    zone = ZoneInfo(tz)
    expected = [
        dt.datetime.fromtimestamp(int(s), zone).strftime("%Y-%m-%d")
        for s in stamps.tolist()
    ]
    np.testing.assert_array_equal(calendar_dates(stamps, tz), expected)
