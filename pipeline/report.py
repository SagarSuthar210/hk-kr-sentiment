"""One self-contained HTML report."""
from html import escape


def bar(value, biggest):
    return f'<span class="bar" style="width:{int(90 * value / biggest) if biggest else 0}px"></span> {value}'


def fmt(v, spec=",.2f"):
    return "–" if v is None or v != v else format(v, spec)


def render(summary, metrics, meta):
    css = """body{font:15px/1.5 system-ui,sans-serif;margin:24px auto;max-width:1100px;padding:0 16px;color:#14213d;background:#fff}
h1,h2{font-family:Georgia,serif}h2{margin-top:36px;border-bottom:3px solid #14213d}.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:7px 9px;border-bottom:1px solid #ddd;text-align:right;white-space:nowrap}
td:first-child,th:first-child{text-align:left}.bar{display:inline-block;height:9px;background:#3a6ea5}
.bullish{color:#087443;font-weight:600}.bearish{color:#b42318;font-weight:600}.note{background:#fff4ce;padding:10px 14px}
@media(prefers-color-scheme:dark){body{background:#10151f;color:#e8ecf3}h2{border-color:#e8ecf3}.note{background:#3d3414}.bullish{color:#5fd39a}.bearish{color:#ff8a80}}"""
    head = ["Ticker", "Mentions", "Sentiment", "Direction", "Price", "Support", "Resistance", "Predicted n+1",
            "Position", "Buzz (24h vs avg)", "Crowd vs price", "Days of forum data"]
    html = [f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>HK and KR sentiment</title><style>{css}</style>",
            "<h1>Hong Kong and Korea: what retail traders are saying</h1>"]
    if meta["demo"]:
        html.append("<p class='note'><b>DEMO: every number on this page is randomly generated. Do not submit it.</b></p>")
    html.append(f"<p>Generated {escape(meta['time'])} UTC. Sentiment scorer: {escape(meta['backend'])}.</p>")
    for market, title in (("HK", "Hong Kong"), ("KR", "Korea")):
        rows = sorted([r for r in summary if r["market"] == market], key=lambda r: (-r["mentions"], -r["sentiment"]))
        top = max([r["mentions"] for r in rows] or [0])
        html.append(f"<h2>{title}</h2><div class='scroll'><table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>")
        for r in rows:
            cells = [f"{escape(r['name'])} ({r['symbol']})", bar(r["mentions"], top), fmt(r["sentiment"], "+.2f"),
                     f"<span class='{r['direction']}'>{r['direction']}</span>", fmt(r["price"]), fmt(r["support"]),
                     fmt(r["resistance"]), fmt(r["predicted_price"]), r["position"], fmt(r["buzz_ratio"], ".1f"),
                     r["divergence"], fmt(r["coverage_days"], ".1f")]
            html.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        html.append("</table></div><h3>Did sentiment help? Out-of-sample check</h3>")
        m = metrics.get(market)
        if m is None:
            html.append("<p>Not enough bars to test. No predictions should be trusted.</p>")
            continue
        html.append("<div class='scroll'><table><tr><th>Model</th><th>Mean error (return)</th><th>Direction correct</th><th>Test rows</th></tr>")
        for x in m.to_dict("records"):
            html.append(f"<tr><td>{x['model'].replace('_', ' ')}</td><td>{x['mae']:.5f}</td><td>{fmt(x['direction_hit'], '.1%')}</td><td>{x['n']}</td></tr>")
        best = m.sort_values("mae").iloc[0]["model"]
        html.append(f"</table></div><p>Lowest error: <b>{best.replace('_', ' ')}</b>. Ten days is a very small sample, so differences may be chance.</p>")
    html.append("<p>A research exercise, not investment advice.</p>")
    return "".join(html)
