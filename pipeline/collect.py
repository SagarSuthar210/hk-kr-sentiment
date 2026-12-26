"""Apify (social), Exa (news) and Yahoo Finance (prices). Raw responses are cached in data/."""
import hashlib, json, os, time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import pandas as pd
import requests

API = "https://api.apify.com/v2"
CACHE = Path("data")


def cached(key, fn, refresh=False):
    path = CACHE / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.json"
    if path.exists() and not refresh:
        return json.loads(path.read_text(encoding="utf-8"))
    out = fn()
    CACHE.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out


def run_actor(actor, payload, max_usd):
    token = os.environ.get("APIFY_TOKEN")
    if not token:
        raise RuntimeError("APIFY_TOKEN is missing: add it to the .env file")
    head = {"Authorization": f"Bearer {token}"}
    r = requests.post(f"{API}/acts/{actor.replace('/', '~')}/runs", headers=head, json=payload,
                      params={"maxTotalChargeUsd": max_usd}, timeout=60)
    r.raise_for_status()
    run = r.json()["data"]
    deadline = time.time() + 900
    while run["status"] in ("READY", "RUNNING"):
        if time.time() > deadline:
            raise RuntimeError(f"{actor} took over 15 minutes")
        time.sleep(5)
        s = requests.get(f"{API}/actor-runs/{run['id']}", headers=head, timeout=60)
        s.raise_for_status()
        run = s.json()["data"]
    d = requests.get(f"{API}/datasets/{run['defaultDatasetId']}/items", headers=head, timeout=120)
    d.raise_for_status()
    items = d.json()
    if run["status"] != "SUCCEEDED":
        print(f"  warning: {actor} ended {run['status']} with {len(items)} rows")
    return items


def first(d, *keys):
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def post(symbol, source, ts, text, likes=0, reposts=0, views=0, followers=None, url=None):
    return dict(symbol=symbol, source=source, ts=ts, text=str(text or "").strip(), likes=likes or 0,
                reposts=reposts or 0, views=views or 0, followers=followers, url=url)


def naver(cfg, asset, since, refresh):
    payload = {"stocks": [asset["symbol"].split(".")[0]], "dateFrom": since.strftime("%Y-%m-%d"),
               "maxResults": cfg["limits"]["naver_posts_per_stock"]}
    rows = cached("naver" + json.dumps(payload),
                  lambda: run_actor(cfg["actors"]["naver"], payload, cfg["max_usd_per_actor_run"]), refresh)
    return [post(asset["symbol"], "naver", x.get("writtenAt"), f"{x.get('title') or ''} {x.get('text') or ''}",
                 x.get("likes"), 0, x.get("views"), url=x.get("url"))
            for x in rows if x.get("type") == "post" and x.get("postType") != "itemNewsPrice"]


def lihkg(cfg, asset, since, refresh):
    lim, actor, cap = cfg["limits"], cfg["actors"]["lihkg"], cfg["max_usd_per_actor_run"]
    search = {"mode": "search", "keywords": [asset["aliases"][0]], "order": "desc_reply_time",
              "dateFrom": f"{cfg['days']}d", "maxItems": lim["lihkg_search_results"]}
    found = cached("lihkg-s" + asset["symbol"] + json.dumps(search),
                   lambda: run_actor(actor, search, cap), refresh)
    ids = [str(x["thread_id"]) for x in found if x.get("thread_id")][: lim["lihkg_threads_per_stock"]]
    replies = []
    if ids:
        thread = {"mode": "thread", "threadIds": ids, "maxItems": len(ids),
                  "maxReplies": lim["lihkg_replies_per_thread"]}
        replies = cached("lihkg-t" + json.dumps(thread), lambda: run_actor(actor, thread, cap), refresh)
    out, seen = [], set()
    for x in found + replies:
        key = x.get("reply_id") or f"t{x.get('thread_id')}"
        if key in seen:
            continue
        seen.add(key)
        text = x.get("own_text") if x.get("reply_id") else f"{x.get('title') or ''} {x.get('own_text') or ''}"
        out.append(post(asset["symbol"], "lihkg", x.get("created_at"), text, x.get("like_count"),
                        url=x.get("thread_url")))
    return out


def mentions(text, alias):
    return alias.lower() in text.lower()


def telegram(cfg, market, assets, refresh):
    channels = cfg["telegram_channels"].get(market) or []
    if not channels:
        print(f"  warning: no Telegram channels set for {market} in config.yaml")
        return []
    payload = {"channels": channels, "maxMessages": cfg["limits"]["telegram_messages"]}
    rows = cached("tg" + json.dumps(payload),
                  lambda: run_actor(cfg["actors"]["telegram"], payload, cfg["max_usd_per_actor_run"]), refresh)
    out = []
    for x in rows:
        text = first(x, "text", "messageText", "content") or ""
        for a in assets:
            if any(mentions(text, al) for al in a["aliases"]):
                out.append(post(a["symbol"], "telegram", first(x, "date", "publishedAt", "datetime"), text,
                                first(x, "reactionsCount", "totalReactions"), first(x, "forwards", "forwardsCount"),
                                first(x, "views", "viewCount"), first(x, "subscribers", "subscriberCount"),
                                first(x, "url", "messageUrl")))
    if rows and all(first(x, "date", "publishedAt", "datetime") is None for x in rows):
        print("  warning: Telegram date field not recognised; check data/ and update collect.py")
    return out


def exa_news(cfg, asset, since, refresh):
    key = os.environ.get("EXA_API_KEY")
    if not key:
        raise RuntimeError("EXA_API_KEY is missing: add it to the .env file")
    body = {"query": f"{asset['name']} ({asset['symbol']}) stock news", "category": "news",
            "numResults": cfg["limits"]["news_per_stock"],
            "startPublishedDate": since.strftime("%Y-%m-%dT00:00:00.000Z"),
            "contents": {"text": {"maxCharacters": 500}}}

    def go():
        r = requests.post("https://api.exa.ai/search", headers={"x-api-key": key}, json=body, timeout=90)
        r.raise_for_status()
        return r.json().get("results", [])

    out = []
    for x in cached("exa" + json.dumps(body), go, refresh):
        ts = x.get("publishedDate")
        if ts and ("T" not in ts or "T00:00:00" in ts):
            ts = ts[:10] + "T23:59:59Z"  # date only: assume end of day, so no look-ahead
        out.append(post(asset["symbol"], "news", ts, f"{x.get('title') or ''}. {x.get('text') or ''}",
                        url=x.get("url")))
    return out


def prices(cfg, symbol):
    import yfinance as yf
    df = yf.Ticker(symbol).history(period=cfg["price_history"], interval=cfg["bar"], auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"no price data for {symbol}")
    df.index = df.index.tz_convert("UTC")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]].dropna(subset=["close"])
    return df


def collect(cfg, refresh=False):
    since = datetime.now(timezone.utc) - timedelta(days=cfg["days"])
    posts, bars, errors = [], {}, []

    def attempt(label, fn):
        try:
            return fn()
        except Exception as e:  # one failed source must not lose the others
            errors.append(f"{label}: {e}")
            print(f"  ERROR {label}: {e}")
            return []

    for market, assets in cfg["assets"].items():
        for a in assets:
            print(f"collecting {a['symbol']}")
            df = attempt(f"price {a['symbol']}", lambda: prices(cfg, a["symbol"]))
            if len(df):
                bars[a["symbol"]] = df
            forum = lihkg if market == "HK" else naver
            posts += attempt(f"forum {a['symbol']}", lambda: forum(cfg, a, since, refresh))
            posts += attempt(f"news {a['symbol']}", lambda: exa_news(cfg, a, since, refresh))
        posts += attempt(f"telegram {market}", lambda: telegram(cfg, market, assets, refresh))
    df = pd.DataFrame(posts, columns=list(post("", "", None, "").keys()))
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce", format="mixed")
    df = df[(df["ts"] >= since) & (df["text"] != "")].drop_duplicates(["symbol", "source", "ts", "text"])
    return df.reset_index(drop=True), bars, errors
