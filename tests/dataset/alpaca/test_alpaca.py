"""The Alpaca store: membership, restamping, resumable months, and the table it loads as."""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pytest

from stable_finance.dataset.datasets.alpaca import (
    ALPACA_SCHEMA,
    decision_times,
    load_month,
    members_on,
    month_members,
    parse_constituents,
)
from stable_finance.dataset.datasets.alpaca.audit import audit, repair
from stable_finance.dataset.datasets.alpaca.download import (
    AlpacaClient,
    day_arrays,
    download_month,
)
from stable_finance.dataset.datasets.alpaca.spec import ALPACA_HUB, default_root, session_epochs
from stable_finance.evaluation.inputs import evaluation_inputs

CSV = (
    "date,tickers\n"
    '2024-02-20,"AAA,BBB,OLD-199702"\n'
    '2024-03-11,"AAA,CCC"\n'
    '2024-04-01,"AAA,CCC,DDD"\n'
)

#: Two sessions, the second an early close.
SESSIONS = [
    {"date": "2024-03-07", "open": "09:30", "close": "16:00",
     "session_open": "0400", "session_close": "2000"},
    {"date": "2024-03-11", "open": "09:30", "close": "13:00",
     "session_open": "0400", "session_close": "1700"},
]


class FakeClient(AlpacaClient):
    """Serves one-minute bars every minute from 09:00 to 16:30 ET, in pages of 50.

    ``OLD`` is a ticker Alpaca only knows by today's mapping (``asof=None``).
    """

    def __init__(self):
        self.calls = []
        self.data_url = "fake"

    def calendar(self, start, end):
        return SESSIONS

    def get(self, url, params):
        self.calls.append(params)
        date = params["start"][:10]
        open_, _ = session_epochs(date, "09:00", "09:00")
        stamps = [open_ + 60 * k for k in range(450)]
        names = [t for t in params["symbols"].split(",")
                 if t != "OLD" or params.get("asof") is None]
        rows = [(s, t) for t in names for s in stamps]
        page = int(params["page_token"] or 0)
        chunk = rows[page * 50:(page + 1) * 50]
        bars = {}
        for s, t in chunk:
            px = 100.0 + (s - open_) / 6000
            bars.setdefault(t, []).append({
                "t": dt.datetime.fromtimestamp(s, dt.UTC).isoformat().replace("+00:00", "Z"),
                "o": px, "h": px + 0.05, "l": px - 0.05, "c": px + 0.01,
                "v": 1000, "vw": px, "n": 10})
        more = (page + 1) * 50 < len(rows)
        return {"bars": bars, "next_page_token": str(page + 1) if more else None}


def test_membership_is_every_snapshot_in_force_during_the_month():
    snapshots = parse_constituents(CSV)
    assert snapshots[0] == ("2024-02-20", ("AAA", "BBB", "OLD"))   # reuse suffix dropped
    members = month_members(snapshots, "2024-03")
    assert members == {"2024-02-20": ["AAA", "BBB", "OLD"], "2024-03-11": ["AAA", "CCC"]}
    assert members_on(members, "2024-03-08") == ["AAA", "BBB", "OLD"]
    assert members_on(members, "2024-03-29") == ["AAA", "CCC"]
    with pytest.raises(ValueError):
        month_members(snapshots, "2024-01")


def test_bars_are_stamped_at_their_end_and_kept_inside_the_session():
    open_, close = session_epochs("2024-03-07", "09:30", "16:00")
    stamp = lambda s: dt.datetime.fromtimestamp(s, dt.UTC).isoformat()   # noqa: E731
    bars = {"X": [{"t": stamp(open_ - 60), "o": 1, "h": 1, "l": 1, "c": 1, "v": 1, "vw": 1, "n": 1},
                  {"t": stamp(open_), "o": 2, "h": 2, "l": 2, "c": 2, "v": 1, "vw": 2, "n": 1},
                  {"t": stamp(close - 60), "o": 3, "h": 3, "l": 3, "c": 3, "v": 1, "vw": 3, "n": 1}]}
    out = day_arrays(bars, session=(open_, close), close=close, timeframe="1Min")
    assert out["timestamp"].tolist() == [open_ + 60, close]
    assert out["close"].tolist() == [2.0, 3.0]
    daily = day_arrays({"X": bars["X"][:1]}, session=(open_, close), close=close,
                       timeframe="1Day")
    assert daily["timestamp"].tolist() == [close]


def test_a_month_downloads_resumes_and_loads_for_evaluation(tmp_path):
    client = FakeClient()
    snapshots = parse_constituents(CSV)
    meta = download_month(client, tmp_path, "2024-03", snapshots=snapshots,
                          today=dt.date(2024, 4, 1), log=lambda *_: None)
    assert meta["complete"] and meta["symbols"] == ["AAA", "BBB", "CCC", "OLD"]
    assert [d["rows"] for d in meta["days"]] == [4 * 390, 4 * 210]   # early close kept short
    assert meta["asof"] == {"OLD": None}
    days = lambda calls: [c for c in calls if c["adjustment"] == "split"]   # noqa: E731
    assert {(c["start"][:10], c["asof"]) for c in days(client.calls) if "OLD" in c["symbols"]} \
        == {("2024-03-07", None), ("2024-03-11", None)}
    assert all(c["asof"] == c["start"][:10] for c in days(client.calls) if "OLD" not in c["symbols"])

    # A finished month is not fetched again; a missing day is, and only it.
    n = len(client.calls)
    download_month(client, tmp_path, "2024-03", snapshots=snapshots,
                   today=dt.date(2024, 4, 1), log=lambda *_: None)
    assert len(client.calls) == n
    (tmp_path / "2024/03/month.json").unlink()
    (tmp_path / "2024/03/2024-03-11.npz").unlink()
    download_month(client, tmp_path, "2024-03", snapshots=snapshots,
                   today=dt.date(2024, 4, 1), log=lambda *_: None)
    assert {c["start"][:10] for c in days(client.calls[n:])} == {"2024-03-11"}

    with pytest.raises(ValueError, match="downloaded with"):
        download_month(client, tmp_path, "2024-03", snapshots=snapshots, timeframe="5Min",
                       today=dt.date(2024, 4, 1), log=lambda *_: None)

    frame = load_month("2024-03", tmp_path)
    assert len(frame["timestamp"]) == 4 * 600 and np.all(np.diff(frame["timestamp"]) >= 0)
    pit = load_month("2024-03", tmp_path, point_in_time=True)
    assert set(pit["ticker"][pit["timestamp"] > session_epochs("2024-03-11", "00:00", "00:00")[0]]) \
        == {"AAA", "CCC"}

    decisions = decision_times("2024-03", tmp_path, 300, stop_before_close_seconds=900)
    assert decisions[0] == session_epochs("2024-03-07", "09:35", "09:35")[0]
    assert decisions.max() <= session_epochs("2024-03-11", "12:45", "12:45")[0]
    realized, market = evaluation_inputs(frame, ALPACA_SCHEMA, decisions, [300, 900],
                                         spread_lookback=1800)
    assert realized.values.shape == (len(decisions), 4, 2)
    assert np.isfinite(realized.values).mean() > 0.9
    assert json.loads((tmp_path / "2024/03/month.json").read_text())["complete"]


def test_the_default_root_is_alpaca_dir_else_the_hub(monkeypatch):
    monkeypatch.delenv("ALPACA_DIR", raising=False)
    assert default_root() == ALPACA_HUB
    monkeypatch.setenv("ALPACA_DIR", "/somewhere")
    assert default_root() == "/somewhere"


def test_audit_flags_a_mis_scaled_name_and_repair_restores_it(tmp_path):
    client = FakeClient()
    download_month(client, tmp_path, "2024-03", snapshots=parse_constituents(CSV),
                   today=dt.date(2024, 4, 1), log=lambda *_: None)
    path = tmp_path / "2024/03/2024-03-07.npz"
    with np.load(path) as z:
        day = {k: z[k] for k in z.files}
    good = day["close"].copy()
    scaled = day["tickers"][day["ticker"]] == "AAA"
    for c in ("open", "high", "low", "close", "vwap"):
        day[c] = np.where(scaled, day[c] * 3, day[c])
    np.savez(path, **day)

    bad = audit(client, tmp_path, log=lambda *_: None)
    assert list(bad) == ["AAA"] and bad["AAA"][0][0] == "2024-03-07"
    assert repair(client, tmp_path, bad, ["AAA"], log=lambda *_: None) == 1
    with np.load(path) as z:
        np.testing.assert_allclose(z["close"], good)
    assert audit(client, tmp_path, log=lambda *_: None) == {}
    assert json.loads((tmp_path / "audit.json").read_text())["bad"] == {}
