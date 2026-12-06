# Stock Market Prediction with External Signals

Can data from outside the market improve daily S&P 500 predictions? This project tests New York City weather and financial-news sentiment.

## Problem

Most stock-prediction models use only past prices and technical indicators. Behavioral finance research suggests that investor mood also moves markets, and earlier studies tied sunshine and cloud cover in exchange cities to small shifts in returns. This project predicts the S&P 500's **daily direction** (up or down) and **daily return**. It checks whether NYC weather, where the major exchanges operate, improves on models that use price history alone. It then tests sentiment from financial news headlines, scored with FinBERT.

## Data

| Source | What | How |
|---|---|---|
| Yahoo Finance | Daily S&P 500 (`^GSPC`) and SPY ETF OHLC and volume | `yfinance` |
| Meteostat (NOAA-derived) | Hourly and daily NYC weather from LaGuardia, with gaps filled from JFK and Newark; forecast values removed | `meteostat` |
| Hugging Face `XJCEO/Bloomberg_Financial_News` | Financial news headlines, Oct 2006 – Nov 2013, scored with FinBERT (`ProsusAI/finbert`) | `datasets`, `transformers` (`scripts/score_news_sentiment.py`) |

## Method

- **Timing:** every feature must be available when a live model would run. In the main setup, the model runs at the 9:30 ET open and predicts SPY's open-to-close return using 06:00–08:59 ET weather. In the secondary setup, it runs after the previous close and predicts ^GSPC's close-to-close return using the previous calendar day's weather. News counts only if it was published before the model runs.
- **Features:** lagged returns, volatility, moving averages, RSI, the overnight gap (open-to-close setup only), and the external variables
- **Models:** linear and logistic regression first, then Random Forest and XGBoost
- **Split:** train 2005–2019, validation 2020–2022 (tuning only), test 2023–2026 (scored once), with yearly expanding-window walk-forward. The news ends in 2013, so the sentiment test uses train June 2010–2011, validation 2012 and test 2013.
- **Metrics:** balanced accuracy, MCC and ROC-AUC for up/down; RMSE, MAE and out-of-sample R² for returns
- **Comparisons:** every model is run with and without the external features and against naive baselines, with block-bootstrap intervals and paired McNemar and Diebold–Mariano tests

## Layout

```
data/raw/         downloaded source data
data/processed/   merged, feature-engineered datasets
notebooks/        analysis notebooks, in order
src/              shared code: features, splits, metrics, significance tests
scripts/          one-off scripts (FinBERT scoring of the news headlines)
report/           LaTeX report and the script that builds its tables
results/          model metrics
figures/          plots
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS, XGBoost also needs OpenMP: `brew install libomp`.

The FinBERT scores are already in `data/raw/news_sentiment.csv.gz`. Recomputing them needs PyTorch and Transformers in a separate environment (on Intel Macs, torch 2.2 needs NumPy 1.x):

```bash
python3.11 -m venv .venv-nlp
.venv-nlp/bin/pip install -r requirements-nlp.txt
.venv-nlp/bin/python scripts/score_news_sentiment.py
```

## Notebooks

1. `01_Data_Collection.ipynb`: downloads ^GSPC and SPY prices and NYC weather (daily and hourly), then saves them to `data/raw/`
2. `02_Baselines.ipynb`: builds `data/processed/dataset_<setup>.csv` for both timing setups, then scores the naive baselines and the price-only models (logistic/ridge, Random Forest, XGBoost) with yearly walk-forward. It tunes on 2020–2022 and scores 2023–2026 once, with block-bootstrap confidence intervals. Results go to `results/baseline_<setup>_*.csv`.
3. `03_Weather_Features.ipynb`: adds weather (raw values and anomalies from normal for the time of year) to the price-only models. It compares each one with the same algorithm without weather, paired on the same test days, using Holm-corrected McNemar and Diebold–Mariano tests. Results go to `results/weather_*.csv`.
4. `04_Sentiment_Features.ipynb`: adds FinBERT news sentiment (mean P(positive) and P(negative) of the headlines published before each prediction) to the price-only models on 2010–2013, and measures how much the same-day pairing leaks. Results go to `results/sentiment_*.csv`.

`03_NLP_Sentiment_Analysis.ipynb` (Blake T. Newell) is the original NLP pipeline: it downloads the news, filters it and scores it with FinBERT. Its daily files in `data/processed/` pair each day's headlines with that day's return, which leaks the target, so use notebook 04's features for modeling.

## Acknowledgments

Claude (Anthropic), an AI coding assistant used through Claude Code, helped develop the code and the report under the team's direction. The team reviewed the code, ran the notebooks and checked the results.
