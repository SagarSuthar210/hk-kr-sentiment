"""Walk-forward Ridge regression on the next bar's return, checked against two baselines."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PRICE = ["ret1", "ret7", "vol", "vchg"]
SENT = ["soc_sent", "soc_buzz", "news_sent", "news_buzz"]


def fit(train, cols):
    return make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(train[cols], train["target"])


def evaluate(frame, folds=5, min_train=40):
    """Train only on earlier timestamps. Sentiment exists for 10 days, so only that window is used."""
    data = frame[frame["window"]].dropna(subset=PRICE + SENT + ["target"])
    times = np.sort(data["close_time"].unique())
    preds = []
    for block in np.array_split(times[len(times) // 2:], folds):
        if not len(block):
            continue
        test = data[data["close_time"].isin(block)]
        train = data[data["close_time"] < block[0]]  # target of the last train bar closes by block[0]
        if len(train) < min_train or test.empty:
            continue
        out = test[["symbol", "close_time", "target"]].copy()
        out["price_only"] = fit(train, PRICE).predict(test[PRICE])
        out["with_sentiment"] = fit(train, PRICE + SENT).predict(test[PRICE + SENT])
        out["no_change"] = 0.0
        preds.append(out)
    if not preds:
        return None, None
    preds = pd.concat(preds)
    rows = []
    for name in ["no_change", "price_only", "with_sentiment"]:
        moved = preds[preds["target"] != 0]
        hit = None if name == "no_change" else float((np.sign(moved[name]) == np.sign(moved["target"])).mean())
        rows.append(dict(model=name, mae=float((preds[name] - preds["target"]).abs().mean()),
                         direction_hit=hit, n=len(preds)))
    return pd.DataFrame(rows), preds


def predict_next(frame):
    data = frame[frame["window"]].dropna(subset=PRICE + SENT)
    train = data.dropna(subset=["target"])
    if len(train) < 40:
        return {}
    model = fit(train, PRICE + SENT)
    last = data.sort_values("close_time").groupby("symbol").tail(1)
    return dict(zip(last["symbol"], model.predict(last[PRICE + SENT])))
