"""Build the modeling datasets for the two timing setups.

Each row is a trading day t. Every feature is available at the moment the model
would run live, and weather comes only from observed hourly data (no forecasts).

``open_to_close`` (main setup): the model runs at the 9:30 ET open of day t.
    Target: SPY log return from the open to the close of t.
    Price features: SPY data up to the close of t-1, plus the overnight gap.
    Weather: observations from 06:00 to 08:59 New York time on day t.

``close_to_close`` (secondary setup): the model runs after the close of t-1.
    Target: ^GSPC log return from the close of t-1 to the close of t.
    Price features: ^GSPC data up to the close of t-1.
    Weather: observations over the whole calendar day t-1. This is a calendar
    day, not the previous trading day, so Monday sees Sunday.

``^GSPC`` isn't used for open-to-close because its Yahoo open often equals the
previous close (stale), especially in 2005-2007 and 2011-2013.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
PROCESSED = ROOT / 'data' / 'processed'
TZ = 'America/New_York'

# Train: model fitting. Val: hyperparameter tuning only. Test: scored once at the end.
SPLITS = {
    'train': (None, '2019-12-31'),
    'val': ('2020-01-01', '2022-12-31'),
    'test': ('2023-01-01', None),
}

TARGET_RET = 'ret'
TARGET_UP = 'up'

PRICE_FEATURES = [
    'ret_lag1', 'ret_lag2', 'ret_lag3', 'ret_lag4', 'ret_lag5',
    'ret_5d', 'ret_20d', 'vol_5', 'vol_20',
    'close_sma10', 'close_sma50', 'close_sma200',
    'rsi_14', 'hl_range', 'oc_ret', 'volume_rel20',
]
# Weather features use the same names in both setups; only the time window differs
WEATHER_VARS = ['temp', 'rhum', 'wspd', 'pres', 'cldc', 'prcp']
WEATHER_FEATURES = [f'w_{v}' for v in WEATHER_VARS]
# Departures from normal for the time of year. Precipitation stays raw: it is mostly zero.
ANOM_VARS = ['temp', 'rhum', 'wspd', 'pres', 'cldc']
WEATHER_ANOM_FEATURES = [f'w_{v}_anom' for v in ANOM_VARS] + ['w_prcp']
CLIMATOLOGY_YEARS = ('2005-01-01', '2019-12-31')  # training years only
CLIMATOLOGY_HALF_WINDOW = 15                      # days either side of each day of year

MORNING_HOURS = (6, 7, 8)  # local hours; the 08:xx observation is in before the 9:30 open

# News sentiment: FinBERT scores of financial headlines (scripts/score_news_sentiment.py).
# The news only covers Oct 2006 - Nov 2013 and is dense only from June 2010, so the
# sentiment test runs on its own period and splits instead of SPLITS.
SENTIMENT_FEATURES = ['s_pos', 's_neg']  # mean FinBERT P(positive), P(negative) per window
SENTIMENT_PERIOD = ('2010-06-01', '2013-11-25')
SENTIMENT_SPLITS = {
    'train': ('2010-06-01', '2011-12-31'),
    'val': ('2012-01-01', '2012-12-31'),
    'test': ('2013-01-01', '2013-11-25'),
}
# NYSE 13:00 early closes in the sentiment period (Christmas Eve 2010 was a full holiday)
EARLY_CLOSES = ['2010-11-26', '2011-11-25', '2012-07-03', '2012-11-23', '2012-12-24', '2013-07-03']

SETUPS = {
    'open_to_close': {
        'prices': 'spy_daily.csv',
        'price_features': PRICE_FEATURES + ['gap'],
        'weather': 'morning',
        'description': 'SPY open(t) -> close(t); morning weather 06:00-08:59 ET on t',
    },
    'close_to_close': {
        'prices': 'sp500_daily.csv',
        'price_features': PRICE_FEATURES,
        'weather': 'prev_day',
        'description': '^GSPC close(t-1) -> close(t); weather over calendar day t-1',
    },
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_prices(filename: str) -> pd.DataFrame:
    return pd.read_csv(RAW / filename, parse_dates=['date'], index_col='date').sort_index()


def load_hourly_weather() -> pd.DataFrame:
    """Observed hourly weather, indexed by New York local time."""
    h = pd.read_csv(RAW / 'nyc_weather_hourly.csv.gz', parse_dates=['time_utc'], index_col='time_utc')
    h.index = h.index.tz_localize('UTC').tz_convert(TZ)
    return h.sort_index()


# ---------------------------------------------------------------------------
# Prices
# ---------------------------------------------------------------------------
def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI, 0-100."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    return 100 - 100 / (1 + gain / loss)


def build_price_features(prices: pd.DataFrame) -> pd.DataFrame:
    """Price features known at the close of t-1, the overnight gap, and both targets.

    Columns ``ret_cc``/``ret_oc`` are the close-to-close and open-to-close log returns
    of day t; ``gap`` is log(open_t / close_{t-1}), known at the open of t.
    """
    close = prices['adj_close']
    adj = prices['adj_close'] / prices['close']   # dividend/split factor, constant within a day
    open_adj = prices['open'] * adj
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
    # Yahoo reports ^GSPC volume 0 on 2023-05-24 (a data error): treat it as missing,
    # and set that day's feature to 0, i.e. "average volume"
    volume = prices['volume'].replace(0, np.nan)
    vol_mean = volume.rolling(20, min_periods=15).mean()
    asof['volume_rel20'] = np.log(volume / vol_mean).where(volume.notna(), 0.0).where(vol_mean.notna())

    feats = asof.shift(1)
    feats['gap'] = np.log(open_adj / close.shift(1))
    feats['ret_cc'] = ret
    feats['ret_oc'] = np.log(prices['close'] / prices['open'])
    return feats


# ---------------------------------------------------------------------------
# Weather
# ---------------------------------------------------------------------------
def _aggregate(hourly: pd.DataFrame, days) -> pd.DataFrame:
    """Daily weather from hourly rows: means, except precipitation, which is summed.

    A day with no observation of a variable stays NaN, which also covers precipitation:
    a missing reading isn't counted as zero.
    """
    g = hourly[WEATHER_VARS].groupby(days)
    out = g.mean()
    out['prcp'] = g['prcp'].sum(min_count=1)
    out.index = pd.to_datetime(out.index)
    return out.add_prefix('w_')


def add_anomalies(daily: pd.DataFrame) -> pd.DataFrame:
    """Add ``w_<var>_anom``: the value minus its normal for that day of year.

    The normal is the training-years (2005-2019) mean for each day of year, smoothed
    with a circular +/-15-day moving average. Only weather is used, never prices, and
    a fixed training-years climatology is known before the validation and test years.
    """
    out = daily.copy()
    doy = out.index.dayofyear
    train = out.loc[CLIMATOLOGY_YEARS[0]:CLIMATOLOGY_YEARS[1]]
    width = 2 * CLIMATOLOGY_HALF_WINDOW + 1
    for v in ANOM_VARS:
        by_doy = train[f'w_{v}'].groupby(train.index.dayofyear).mean().reindex(range(1, 367))
        wrapped = pd.concat([by_doy.iloc[-CLIMATOLOGY_HALF_WINDOW:], by_doy, by_doy.iloc[:CLIMATOLOGY_HALF_WINDOW]])
        normal = wrapped.rolling(width, center=True, min_periods=1).mean().iloc[
            CLIMATOLOGY_HALF_WINDOW:-CLIMATOLOGY_HALF_WINDOW]
        out[f'w_{v}_anom'] = out[f'w_{v}'] - normal.reindex(doy).to_numpy()
    return out


def morning_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Weather observed 06:00-08:59 local time, indexed by that calendar day."""
    m = hourly[hourly.index.hour.isin(MORNING_HOURS)]
    return add_anomalies(_aggregate(m, m.index.date))


def prev_day_weather(hourly: pd.DataFrame) -> pd.DataFrame:
    """Weather over the whole previous calendar day, indexed by the day it is used on.

    Anomalies are computed on the weather day itself, before the one-day shift.
    """
    daily = add_anomalies(_aggregate(hourly, hourly.index.date))
    daily.index = daily.index + pd.Timedelta(days=1)
    return daily


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def build_dataset(setup: str) -> pd.DataFrame:
    cfg = SETUPS[setup]
    feats = build_price_features(load_prices(cfg['prices']))
    target = feats['ret_oc'] if setup == 'open_to_close' else feats['ret_cc']

    data = feats[cfg['price_features']].copy()
    data[TARGET_RET] = target
    data[TARGET_UP] = (target > 0).astype(int)

    hourly = load_hourly_weather()
    weather = morning_weather(hourly) if cfg['weather'] == 'morning' else prev_day_weather(hourly)
    data = data.join(weather.reindex(data.index))

    # Drop warm-up rows (200-day SMA) and any day without a target
    return data.dropna(subset=cfg['price_features'] + [TARGET_RET])


def split(data: pd.DataFrame, name: str, splits: dict = SPLITS) -> pd.DataFrame:
    start, end = splits[name]
    return data.loc[start:end]


# ---------------------------------------------------------------------------
# News sentiment
# ---------------------------------------------------------------------------
def load_news_sentiment() -> pd.DataFrame:
    """Headline-level FinBERT scores with ``available``: when the article was public.

    ``available`` is the article timestamp in New York time, but never earlier than the
    start of the date in its URL.
    """
    s = pd.read_csv(RAW / 'news_sentiment.csv.gz', parse_dates=['published_utc'])
    published = s['published_utc'].dt.tz_localize('UTC').dt.tz_convert(TZ)
    url_start = pd.to_datetime(s['url_date']).dt.tz_localize(TZ)
    s['available'] = published.where(published >= url_start, url_start)
    return s.sort_values('available').reset_index(drop=True)


def sentiment_cutoffs(trading_days: pd.DatetimeIndex, setup: str) -> pd.Series:
    """The moment the model runs for each trading day t; only news before it is used.

    open_to_close: 09:30 ET on t. close_to_close: the close of t-1 (16:00 ET, or 13:00
    on early-close days), because the target starts at that close.
    """
    days = pd.DatetimeIndex(trading_days).sort_values()
    if setup == 'open_to_close':
        cut = pd.Series(days + pd.Timedelta(hours=9, minutes=30), index=days)
    else:
        close = pd.Series(pd.Timedelta(hours=16), index=days)
        close[close.index.isin(pd.to_datetime(EARLY_CLOSES))] = pd.Timedelta(hours=13)
        cut = pd.Series(days + close.to_numpy(), index=days).shift(1)
    return cut.dt.tz_localize(TZ)


def sentiment_features(news: pd.DataFrame, cutoffs: pd.Series) -> pd.DataFrame:
    """Average sentiment of the news published since the previous cutoff.

    Each article goes to the first trading day whose cutoff is strictly after it, so news
    from weekends, holidays and overnight carries forward to the next prediction. Days
    with no articles get NaN scores and ``s_count`` 0.
    """
    cut = cutoffs.dropna()
    row = np.searchsorted(cut.to_numpy(), news['available'].to_numpy(), side='right')
    keep = row < len(cut)  # published after the last cutoff: no row to use it
    g = news.loc[keep, ['positive', 'negative']].groupby(cut.index[row[keep]])
    out = pd.DataFrame({'s_pos': g['positive'].mean(), 's_neg': g['negative'].mean(),
                        's_count': g.size()}).reindex(cutoffs.index)
    out['s_count'] = out['s_count'].fillna(0).astype(int)
    return out


def build_sentiment_dataset(setup: str) -> pd.DataFrame:
    """``build_dataset(setup)`` plus the sentiment columns, limited to SENTIMENT_PERIOD."""
    data = build_dataset(setup)
    days = load_prices(SETUPS[setup]['prices']).index
    sent = sentiment_features(load_news_sentiment(), sentiment_cutoffs(days, setup))
    return data.join(sent).loc[SENTIMENT_PERIOD[0]:SENTIMENT_PERIOD[1]]
