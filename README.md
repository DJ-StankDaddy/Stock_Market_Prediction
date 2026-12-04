# Stock Market Prediction with External Signals

Can data from outside the market improve daily S&P 500 predictions? This project tests New York City weather first and social-media sentiment later.

## Problem

Most stock-prediction models use only past prices and technical indicators. Behavioral finance research suggests that investor mood also moves markets, and earlier studies tied sunshine and cloud cover in exchange cities to small shifts in returns. This project predicts the S&P 500's **daily direction** (up or down) and **daily return**. It checks whether NYC weather, where the major exchanges operate, improves on models that use price history alone. If time allows, it adds sentiment from financial forums and posts.

## Data

| Source | What | How |
|---|---|---|
| Yahoo Finance | Daily S&P 500 (`^GSPC`) and SPY ETF OHLC and volume | `yfinance` |
| Meteostat (NOAA-derived) | Hourly and daily NYC weather from LaGuardia, with gaps filled from JFK and Newark; forecast values removed | `meteostat` |
| Reddit / X *(extension)* | Daily sentiment scores from a pretrained NLP model | TBD |

## Method

- **Timing:** every feature must be available when a live model would run. In the main setup, the model runs at the 9:30 ET open and predicts SPY's open-to-close return using 06:00–08:59 ET weather. In the secondary setup, it runs after the previous close and predicts ^GSPC's close-to-close return using the previous calendar day's weather.
- **Features:** lagged returns, volatility, moving averages, RSI, the overnight gap (open-to-close setup only), and the external variables
- **Models:** linear and logistic regression first, then Random Forest and XGBoost
- **Split:** train 2005–2019, validation 2020–2022 (tuning only), test 2023–2026 (scored once), with yearly expanding-window walk-forward
- **Metrics:** balanced accuracy, MCC and ROC-AUC for up/down; RMSE, MAE and out-of-sample R² for returns
- **Comparisons:** every model is run with and without the external features and against naive baselines, with block-bootstrap intervals and paired McNemar and Diebold–Mariano tests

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

1. `01_Data_Collection.ipynb`: downloads ^GSPC and SPY prices and NYC weather (daily and hourly), then saves them to `data/raw/`
2. `02_Baselines.ipynb`: builds `data/processed/dataset_<setup>.csv` for both timing setups, then scores the naive baselines and the price-only models (logistic/ridge, Random Forest, XGBoost) with yearly walk-forward. It tunes on 2020–2022 and scores 2023–2026 once, with block-bootstrap confidence intervals. Results go to `results/baseline_<setup>_*.csv`.
3. `03_Weather_Features.ipynb`: adds weather (raw values and anomalies from normal for the time of year) to the price-only models. It compares each one with the same algorithm without weather, paired on the same test days, using Holm-corrected McNemar and Diebold–Mariano tests. Results go to `results/weather_*.csv`.
