"""Build the modeling dataset: price features, aligned weather, and targets.

Timing convention: row t is a trading day. The targets describe the move from
the close of t-1 to the close of t. Every price feature uses only data available
at the close of t-1, so a model could be run after the previous close.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'

# Train: model fitting. Val: hyperparameter tuning only. Test: scored once at the end.
SPLITS = {
    'train': (None, '2019-12-31'),
    'val': ('2020-01-01', '2022-12-31'),
    'test': ('2023-01-01', None),
}

TARGET_RET = 'ret'
TARGET_UP = 'up'

# Columns dropped from the weather data: almost never recorded (see notebook 01)
WEATHER_DROP = ['wpgt', 'tsun']


def load_prices() -> pd.DataFrame:
    return pd.read_csv(RAW / 'sp500_daily.csv', parse_dates=['date'], index_col='date').sort_index()


def load_weather() -> pd.DataFrame:
    return pd.read_csv(RAW / 'nyc_weather_daily.csv', parse_dates=['date'], index_col='date').sort_index()


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI, 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return 100 - 100 / (1 + gain / loss)


def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Targets for day t plus price features known at the close of t-1."""
    close = prices['adj_close']
    ret = np.log(close).diff()

    # Computed as of each day's close, then shifted one day so row t only sees t-1
    asof = pd.DataFrame(index=prices.index)
    for k in range(1, 6):
        asof[f'ret_lag{k}'] = ret.shift(k - 1)
    asof['ret_5d'] = ret.rolling(5).sum()
    asof['ret_20d'] = ret.rolling(20).sum()
    asof['vol_5'] = ret.rolling(5).std()
    asof['vol_20'] = ret.rolling(20).std()
    for w in (10, 50, 200):
        asof[f'close_sma{w}'] = close / close.rolling(w).mean() - 1
    asof['rsi_14'] = _rsi(close)
    asof['hl_range'] = np.log(prices['high'] / prices['low'])
    asof['oc_ret'] = np.log(prices['close'] / prices['open'])
    # Yahoo reports volume 0 on 2023-05-24 (a data error): treat it as missing,
    # and set that day's feature to 0, i.e. "average volume"
    volume = prices['volume'].replace(0, np.nan)
    vol_mean = volume.rolling(20, min_periods=15).mean()
    asof['volume_rel20'] = np.log(volume / vol_mean).where(volume.notna(), 0.0).where(vol_mean.notna())

    feats = asof.shift(1)
    # ret_lag1 was ret.shift(0) before the shift, so it is now yesterday's return
    feats[TARGET_RET] = ret
    feats[TARGET_UP] = (ret > 0).astype(int)
    return feats


PRICE_FEATURES = [
    'ret_lag1', 'ret_lag2', 'ret_lag3', 'ret_lag4', 'ret_lag5',
    'ret_5d', 'ret_20d', 'vol_5', 'vol_20',
    'close_sma10', 'close_sma50', 'close_sma200',
    'rsi_14', 'hl_range', 'oc_ret', 'volume_rel20',
]


def align_weather(weather: pd.DataFrame, trading_days: pd.DatetimeIndex) -> pd.DataFrame:
    """Two versions of each weather variable for trading day t.

    - ``w_<col>``: same calendar day (the sunshine-study setup, but a full-day
      summary is not fully known at the open)
    - ``w_<col>_prev``: previous calendar day, fully known before the open

    Previous *calendar* day, not previous trading day, so Monday sees Sunday.
    Gaps are left as NaN; imputation must be fit on training data only.
    """
    w = weather.drop(columns=WEATHER_DROP, errors='ignore')
    full = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq='D'))
    same = full.reindex(trading_days).add_prefix('w_')
    prev = full.shift(1).reindex(trading_days).add_prefix('w_').add_suffix('_prev')
    return pd.concat([same, prev], axis=1)


def build_dataset() -> pd.DataFrame:
    prices = load_prices()
    data = build_price_features(prices)
    data = data.join(align_weather(load_weather(), data.index))
    # Drop warm-up rows (200-day SMA) and any day without a target
    return data.dropna(subset=PRICE_FEATURES + [TARGET_RET])


def split(data: pd.DataFrame, name: str) -> pd.DataFrame:
    start, end = SPLITS[name]
    return data.loc[start:end]
