import pandas as pd
from pipeline import features


def test_no_look_ahead():
    idx = pd.DatetimeIndex(["2026-12-21 01:30", "2026-12-21 02:30", "2026-12-21 03:30"], tz="UTC")
    bars = pd.DataFrame(dict(open=1.0, high=1.0, low=1.0, close=1.0, volume=1), index=idx)
    posts = pd.DataFrame([dict(symbol="X", source="forum", ts=pd.Timestamp("2026-12-21 02:31", tz="UTC"),
                               score=1.0, likes=0, reposts=0, views=0, followers=None)])
    f = features.build(bars, posts, "HK", "X", pd.Timestamp("2026-12-22", tz="UTC"))
    assert f["soc_sent"].tolist() == [0.0, 1.0, 1.0]  # never visible before it was posted


def test_lunch_break_cutoff():
    idx = pd.DatetimeIndex(["2026-12-21 03:30"], tz="UTC")  # 11:30 in Hong Kong
    assert features.close_times(idx, "HK")[0] == pd.Timestamp("2026-12-21 04:00", tz="UTC")
