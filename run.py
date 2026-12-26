import argparse, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from pipeline import collect, demo, features, model, report, sentiment


def load_env():
    if Path(".env").exists():
        for line in Path(".env").read_text(encoding="utf-8-sig").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def check_predictions(out, bars):
    """Fill in what really happened for predictions saved by earlier runs."""
    path = out / "predictions.csv"
    if not path.exists():
        return
    log = pd.read_csv(path)
    log["actual"] = log.get("actual", np.nan)
    for i, r in log[log["actual"].isna()].iterrows():
        df = bars.get(r["symbol"])
        if df is None:
            continue
        later = df[df.index > pd.Timestamp(r["bar_start"])]
        market = "HK" if r["symbol"].endswith(".HK") else "KR"
        if len(later) and features.close_times(later.index[:1], market)[0] <= pd.Timestamp.now(tz="UTC"):
            log.loc[i, "actual"] = later["close"].iloc[0]
    log.to_csv(path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="random data, no keys or internet needed")
    ap.add_argument("--refresh", action="store_true", help="ignore the cache and scrape again (costs money)")
    args = ap.parse_args()
    load_env()
    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path("output/demo" if args.demo else "output")
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        os.environ["SENTIMENT_BACKEND"] = "lexicon"
        posts, bars, errors = demo.make(cfg)
    else:
        posts, bars, errors = collect.collect(cfg, args.refresh)
        check_predictions(out, bars)
    posts["score"], backend = sentiment.score(posts["text"].tolist())
    posts.to_csv(out / "posts.csv", index=False)

    summary, metrics, log = [], {}, []
    now = pd.Timestamp.now(tz="UTC")
    for market, assets in cfg["assets"].items():
        frames = {a["symbol"]: features.build(bars[a["symbol"]], posts, market, a["symbol"], now)
                  for a in assets if a["symbol"] in bars}
        if not frames:
            continue
        pooled = pd.concat(frames.values())
        table, preds = model.evaluate(pooled)
        metrics[market] = table
        nexts = model.predict_next(pooled)
        if preds is not None:
            preds.to_csv(out / f"backtest_{market}.csv", index=False)
        # only suggest a position if sentiment beat both baselines out of sample
        useful = table is not None and table.sort_values("mae").iloc[0]["model"] == "with_sentiment"
        for a in assets:
            s = a["symbol"]
            if s not in frames:
                continue
            f, p = frames[s], posts[posts["symbol"] == s]
            w = features.weight(p)
            sent = float((p["score"] * w).sum() / w.sum()) if len(p) else 0.0
            price = float(f["close"].iloc[-1])
            support, resistance = features.levels(f)
            ret = nexts.get(s)
            position = "flat"
            if useful and ret is not None and abs(ret) > 0.002:
                position = "long" if ret > 0 else "short"
            social = p[p["source"] != "news"]
            coverage = (now - social["ts"].min()).total_seconds() / 86400 if len(social) else 0.0
            recent = int((social["ts"] >= now - pd.Timedelta(hours=24)).sum())
            move = f["close"].iloc[-1] / f["close"].iloc[-8] - 1 if len(f) > 8 else 0
            div = "crowd up, price down" if sent > 0.1 and move < 0 else \
                  "crowd down, price up" if sent < -0.1 and move > 0 else "in line"
            summary.append(dict(
                market=market, symbol=s, name=a["name"], price=price, mentions=len(social), sentiment=sent,
                direction="bullish" if sent > 0.05 else "bearish" if sent < -0.05 else "neutral",
                position=position, support=support, resistance=resistance,
                predicted_price=None if ret is None else float(price * (1 + ret)),
                buzz_ratio=recent / (len(social) / coverage) if len(social) and coverage >= 1 else None,
                divergence=div, coverage_days=coverage, price_as_of=str(f["close_time"].iloc[-1])))
            if ret is not None:
                log.append(dict(made_at=str(now), symbol=s, bar_start=str(f.index[-1]), close=price,
                                predicted=price * (1 + ret), actual=np.nan))
    meta = dict(demo=args.demo, backend=backend, time=now.strftime("%Y-%m-%d %H:%M"))
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    (out / "report.html").write_text(report.render(summary, metrics, meta), encoding="utf-8")
    path = out / "predictions.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    new = pd.concat([old, pd.DataFrame(log)], ignore_index=True)
    if len(new):
        new.drop_duplicates(["symbol", "bar_start"]).to_csv(path, index=False)
    (out / "run_info.json").write_text(json.dumps({**meta, "errors": errors, "actors": cfg["actors"]}, indent=2))
    print(f"\nDone. Open {out / 'report.html'}" + (f"  ({len(errors)} errors, see run_info.json)" if errors else ""))


if __name__ == "__main__":
    main()
