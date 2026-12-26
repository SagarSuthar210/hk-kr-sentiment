"""Random data to check the code runs. It means nothing."""
import numpy as np
import pandas as pd


def make(cfg):
    rng = np.random.default_rng(7)
    now = pd.Timestamp.now(tz="UTC")
    posts, bars = [], {}
    for market, assets in cfg["assets"].items():
        hours = [1.5, 2.5, 3.5, 5, 6, 7] if market == "HK" else [0, 1, 2, 3, 4, 5, 6]
        days = pd.bdate_range(end=now.date(), periods=40)
        idx = pd.DatetimeIndex([pd.Timestamp(d.date(), tz="UTC") + pd.Timedelta(hours=h) for d in days for h in hours])
        for a in assets:
            close = 100 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
            bars[a["symbol"]] = pd.DataFrame(dict(open=close, high=close * 1.004, low=close * 0.996,
                                                  close=close, volume=rng.integers(1000, 9000, len(idx))), index=idx)
            for _ in range(int(rng.integers(100, 400))):
                posts.append(dict(symbol=a["symbol"], source=str(rng.choice(["forum", "telegram", "news"])),
                                  ts=now - pd.Timedelta(hours=float(rng.uniform(0, 239))),
                                  text=str(rng.choice(["buy rally", "sell plunge", "hold", "gain", "loss"])),
                                  likes=int(rng.integers(0, 20)), reposts=0, views=int(rng.integers(0, 500)),
                                  followers=None, url=None))
    return pd.DataFrame(posts), bars, []
