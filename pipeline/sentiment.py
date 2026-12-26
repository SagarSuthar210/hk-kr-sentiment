"""Score text from -1 to +1. Uses a multilingual model if installed, otherwise a small word list."""
import os
import numpy as np

POS = ["升", "漲", "爆升", "好倉", "買入", "撈底", "利好", "突破", "上車", "看好", "상승", "매수", "급등", "호재", "가즈아",
       "반등", "돌파", "상한가", "bull", "buy", "surge", "rally", "beat", "upgrade", "gain", "record high"]
NEG = ["跌", "插水", "淡倉", "沽", "利淡", "蟹貨", "走貨", "看淡", "下跌", "하락", "매도", "급락", "악재", "손절", "폭락",
       "하한가", "물렸", "bear", "sell", "plunge", "slump", "miss", "downgrade", "loss", "lawsuit"]
MODEL = "lxyuan/distilbert-base-multilingual-cased-sentiments-student"


def lexicon(text):
    t = text.lower()
    p, n = sum(t.count(w) for w in POS), sum(t.count(w) for w in NEG)
    return (p - n) / (p + n) if p + n else 0.0


def score(texts):
    """Return (scores, backend name)."""
    texts = [str(t)[:1000] for t in texts]
    if os.environ.get("SENTIMENT_BACKEND") != "lexicon":
        try:
            from transformers import pipeline
            clf = pipeline("text-classification", model=MODEL, top_k=None, truncation=True, max_length=256)
            out = []
            for res in clf(texts, batch_size=32):
                p = {r["label"].lower(): r["score"] for r in res}
                out.append(p.get("positive", 0) - p.get("negative", 0))
            return np.array(out), MODEL
        except Exception as e:
            print(f"  model unavailable ({type(e).__name__}); using the word list")
    return np.array([lexicon(t) for t in texts]), "word list (weak: install requirements-model.txt)"
