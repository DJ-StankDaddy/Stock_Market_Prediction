# Stock Market Prediction with External Signals

Can data from outside the market improve daily S&P 500 predictions? This project tests New York City weather first and social-media sentiment later.

## Problem

Most stock-prediction models use only past prices and technical indicators. Behavioral finance research suggests that investor mood also moves markets, and earlier studies tied sunshine and cloud cover in exchange cities to small shifts in returns. This project predicts the S&P 500's **daily direction** (up or down) and **daily return**. It checks whether NYC weather, where the major exchanges operate, improves on models that use price history alone. If time allows, it adds sentiment from financial forums and posts.

## Data

| Source | What | How |
|---|---|---|
| Yahoo Finance | Daily S&P 500 (`^GSPC`) OHLC and volume | `yfinance` |
| Meteostat (NOAA-derived) | Daily NYC weather from LaGuardia, with gaps filled from JFK and Newark | `meteostat` |
| Reddit / X *(extension)* | Daily sentiment scores from a pretrained NLP model | TBD |

## Method

- **Features:** lagged returns, volatility, moving averages, RSI, and the external variables
- **Models:** linear and logistic regression first, then Random Forest and XGBoost
- **Split:** by date, training on older data and testing on newer data, so no future information leaks into training
- **Metrics:** RMSE and MAE for returns; accuracy, F1 and directional accuracy for up/down
- **Comparisons:** every model is run with and without the external features, and against a naive baseline

## Layout

```
data/raw/         downloaded source data
data/processed/   merged, feature-engineered datasets
notebooks/        analysis notebooks, in order
src/              shared code: features, splits, metrics, significance tests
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

## Notebooks

1. `01_Data_Collection.ipynb`: downloads S&P 500 prices and NYC weather, then saves them to `data/raw/`
2. `02_Baselines.ipynb`: builds `data/processed/dataset.csv`, then scores the naive baselines and the price-only models (logistic/ridge, Random Forest, XGBoost) with yearly walk-forward. It tunes on 2020–2022 and scores 2023–2026 once, with block-bootstrap confidence intervals. Results go to `results/baseline_*.csv`.
