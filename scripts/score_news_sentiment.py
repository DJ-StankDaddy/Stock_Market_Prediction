"""Score financial news headlines with FinBERT and save one row per headline.

Source: the Hugging Face dataset ``XJCEO/Bloomberg_Financial_News`` (an unofficial
collection of Bloomberg articles, Oct 2006 - Nov 2013). It is streamed, and only the
headline, timestamp and link are read, so the full article text is never stored.

Output: ``data/raw/news_sentiment.csv.gz`` with one row per kept headline:
    published_utc  article timestamp (UTC; see below)
    url_date       date in the article URL (New York date of first publication)
    positive, negative, neutral   FinBERT probabilities
The headline text itself is not saved.

Timestamps are UTC: the daily U.S. stock-market wrap peaks at 20:00 UTC in summer and
21:00 UTC in winter, i.e. just after the 16:00 ET close in both seasons. They are
sometimes later than the URL date (likely last-updated times), which is conservative:
an article is never treated as available before it was published.

Headlines are kept if they contain a market keyword as a whole word ("fed" matches
"Fed" but not "Federation"; "dow" matches "Dow" but not "down").

FinBERT needs ``transformers`` and ``torch`` (see requirements-nlp.txt). On Intel Macs
torch stops at 2.2.2, so use a separate environment:
    python3.11 -m venv .venv-nlp
    .venv-nlp/bin/pip install -r requirements-nlp.txt
    .venv-nlp/bin/python scripts/score_news_sentiment.py
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data' / 'raw' / 'news_sentiment.csv.gz'
DATASET = 'XJCEO/Bloomberg_Financial_News'
MODEL = 'ProsusAI/finbert'

KEYWORDS = [
    'stock', 'stocks', 'market', 'markets', 's&p', 'dow', 'nasdaq', 'investor',
    'investors', 'federal reserve', 'fed', 'inflation', 'interest rate', 'economy',
    'economic', 'recession', 'earnings', 'shares', 'bond', 'bonds', 'wall street',
    'trading', 'equity', 'equities',
]
# Whole words only; '&' counts as part of a word so "s&p" isn't split
KEYWORD_PATTERN = r'(?<![\w&])(?:' + '|'.join(re.escape(k) for k in KEYWORDS) + r')(?![\w&])'


def load_headlines(cache: Path | None) -> pd.DataFrame:
    if cache is not None and cache.exists():
        return pd.read_parquet(cache)
    from datasets import load_dataset
    ds = load_dataset(DATASET, split='train', streaming=True)
    df = pd.DataFrame([(r['Headline'], r['Date'], r['Link']) for r in ds],
                      columns=['headline', 'date', 'link'])
    if cache is not None:
        df.to_parquet(cache, index=False)
    return df


def score(headlines: list[str], batch_size: int = 64) -> np.ndarray:
    """FinBERT probabilities, columns (positive, negative, neutral)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL).eval()
    cols = [model.config.label2id[k] for k in ('positive', 'negative', 'neutral')]
    order = np.argsort([len(h) for h in headlines])  # similar lengths -> less padding
    out = np.empty((len(headlines), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            idx = order[i:i + batch_size]
            enc = tok([headlines[j] for j in idx], padding=True, truncation=True,
                      max_length=64, return_tensors='pt')
            out[idx] = torch.softmax(model(**enc).logits, dim=-1)[:, cols].numpy()
            if (i // batch_size) % 100 == 0:
                print(f'{i:>6} / {len(order)}', flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--cache', type=Path, default=None,
                    help='parquet file to save/reuse the streamed headlines')
    args = ap.parse_args()

    news = load_headlines(args.cache).dropna(subset=['headline', 'date'])
    news = news[news['headline'].str.contains(KEYWORD_PATTERN, case=False, regex=True)]
    news = news.drop_duplicates(subset=['headline', 'date']).reset_index(drop=True)
    print(f'{len(news)} headlines kept')

    probs = score(news['headline'].astype(str).tolist())
    out = pd.DataFrame({
        'published_utc': pd.to_datetime(news['date']),
        'url_date': news['link'].str.extract(r'/news/(\d{4}-\d{2}-\d{2})/')[0],
        'positive': probs[:, 0], 'negative': probs[:, 1], 'neutral': probs[:, 2],
    }).sort_values('published_utc')
    out.to_csv(OUT, index=False, float_format='%.5f')
    print(f'saved {len(out)} rows to {OUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
