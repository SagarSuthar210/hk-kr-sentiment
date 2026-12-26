# HK and Korea sentiment → next-bar price prediction

Collects 10 days of forum posts (LIHKG, Naver, Telegram via Apify) and news (Exa) for 5 Hong Kong and
5 Korean stocks, scores sentiment, ranks tickers, and predicts the next hourly close.

## Run
    python -m venv .venv
    source .venv/bin/activate            # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    pip install -r requirements-model.txt   # better sentiment; large download
    python run.py --demo                 # random data, checks your setup
    cp .env.example .env                 # Windows: copy .env.example .env   then paste your keys
    # add Telegram channels in config.yaml
    python run.py                        # real run; open output/report.html
    python run.py --refresh              # later: new data, and checks earlier predictions

## Actors
| Source | Actor ID |
|---|---|
| LIHKG (HK) | claude_code_reviewer/lihkg-scraper-en |
| Naver 종목토론실 (KR) | hgservices/naver-stock-discussion-scraper |
| Telegram (both) | automation-lab/telegram-scraper |

## Method
- All times are UTC. A post counts only for bars closing at or after it was published.
- Target: next hourly return. Ridge regression, walk-forward, pooled per exchange.
- Compared with "no change" and price-only baselines. A position is suggested only if sentiment beats both.
- Engagement weights the sentiment score.

## Limitations
- About 7 trading days of sentiment is too little to show a reliable edge.
- Follower counts are mostly unavailable from these sources.
- Post caps may mean busy boards cover less than 10 days (see the report column).
- LIHKG replies come from a few matched threads, and replies may drift off topic.
- Telegram and news relevance rely on name matching.
- Yahoo prices can be delayed or incomplete.
