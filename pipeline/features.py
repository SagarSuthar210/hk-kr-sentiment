"""Align posts to price bars without look-ahead, and build model features."""
import numpy as np
import pandas as pd

SESSIONS = {"HK": ("Asia/Hong_Kong", ["12:00", "16:00"]), "KR": ("Asia/Seoul", ["15:30"])}


def close_times(index, market):
    """UTC time each bar closes: start + 1h, cut off at the session break or close."""
    tz, ends = SESSIONS[market]
    out = []
    for start in index:
        local = start.tz_convert(tz)
        close = local + pd.Timedelta(hours=1)
        for e in ends:
            end = pd.Timestamp(f"{local.date()} {e}", tz=tz)
            if local < end < close:
                close = end
        out.append(close.tz_convert("UTC"))
    return pd.DatetimeIndex(out)


def weight(posts):
    reach = posts["likes"] + posts["reposts"] + posts["views"] / 100
    followers = pd.to_numeric(posts["followers"], errors="coerce").fillna(0)
    return 1 + np.log1p(reach.clip(lower=0).astype(float)) + 0.2 * np.log1p(followers)


def build(bars, posts, market, symbol, now=None):
    now = now or pd.Timestamp.now(tz="UTC")
    df = bars.sort_index().copy()
    df["close_time"] = close_times(df.index, market)
    df = df[df["close_time"] <= now].copy()  # drop the unfinished bar
    p = posts[posts["symbol"] == symbol].copy()
    # a post belongs to the first bar that closes at or after it was published
    p["bar"] = np.searchsorted(df["close_time"].values, p["ts"].values, side="left")
    p = p[p["bar"] < len(df)]
    p["w"] = weight(p)
    p["ws"] = p["w"] * p["score"]
    for kind, part in (("soc", p[p["source"] != "news"]), ("news", p[p["source"] == "news"])):
        g = part.groupby("bar")[["ws", "w"]].sum().reindex(range(len(df)), fill_value=0)
        n = part.groupby("bar").size().reindex(range(len(df)), fill_value=0)
        roll_w = g["w"].rolling(7, min_periods=1).sum()
        df[f"{kind}_sent"] = (g["ws"].rolling(7, min_periods=1).sum() / roll_w.where(roll_w > 0)).fillna(0).values
        df[f"{kind}_buzz"] = np.log1p(n.rolling(7, min_periods=1).sum()).values
    df["ret1"] = df["close"].pct_change()
    df["ret7"] = df["close"].pct_change(7)
    df["vol"] = df["ret1"].rolling(14).std()
    df["vchg"] = np.log1p(df["volume"]) - np.log1p(df["volume"]).rolling(14).mean()
    df["target"] = df["close"].shift(-1) / df["close"] - 1
    df["symbol"] = symbol
    df["window"] = df["close_time"] >= now - pd.Timedelta(days=10)
    return df


def levels(df, k=3):
    """Nearest swing low below and swing high above the latest close."""
    price = df["close"].iloc[-1]
    lows = df["low"][df["low"] == df["low"].rolling(2 * k + 1, center=True).min()]
    highs = df["high"][df["high"] == df["high"].rolling(2 * k + 1, center=True).max()]
    below, above = lows[lows < price], highs[highs > price]
    return (float(below.max()) if len(below) else float(df["low"].min()),
            float(above.min()) if len(above) else float(df["high"].max()))
