"""Metrics, naive baselines, walk-forward evaluation, and significance tests."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score,
                             matthews_corrcoef, roc_auc_score)


# ---------------------------------------------------------------------------
# Naive baselines, written as sklearn estimators so they run through the same code
# ---------------------------------------------------------------------------
class LagSignClassifier(ClassifierMixin, BaseEstimator):
    """Predict up if sign * ret_lag1 > 0. sign=+1 is persistence, -1 is mean reversion."""

    def __init__(self, sign: int = 1, lag_col: str = 'ret_lag1'):
        self.sign = sign
        self.lag_col = lag_col

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def decision_function(self, X):
        return self.sign * X[self.lag_col].to_numpy()

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-1e3 * self.decision_function(X)))
        return np.column_stack([1 - p, p])


class LagRegressor(RegressorMixin, BaseEstimator):
    """Predict today's return equals yesterday's."""

    def __init__(self, lag_col: str = 'ret_lag1'):
        self.lag_col = lag_col

    def fit(self, X, y):
        return self

    def predict(self, X):
        return X[self.lag_col].to_numpy()


class ZeroRegressor(RegressorMixin, BaseEstimator):
    """Random walk: predict a return of zero."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def classification_metrics(y_true, y_pred, y_score=None) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'mcc': matthews_corrcoef(y_true, y_pred),
        'f1_up': f1_score(y_true, y_pred, zero_division=0),
        'pct_pred_up': y_pred.mean(),
    }
    if y_score is not None and np.unique(y_score).size > 1:
        out['roc_auc'] = roc_auc_score(y_true, y_score)
    else:
        out['roc_auc'] = 0.5  # a constant score carries no ranking information
    return out


def regression_metrics(y_true, y_pred, benchmark_mean: float) -> dict:
    """RMSE/MAE plus out-of-sample R^2 against the training-mean forecast.

    ``directional_accuracy`` counts days where the predicted sign matches the
    actual sign (a prediction of exactly 0 counts as "down").
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    err = y_true - y_pred
    sse_bench = np.sum((y_true - benchmark_mean) ** 2)
    return {
        'rmse': np.sqrt(np.mean(err ** 2)),
        'mae': np.mean(np.abs(err)),
        'r2_oos': 1 - np.sum(err ** 2) / sse_bench,
        'directional_accuracy': np.mean((y_pred > 0) == (y_true > 0)),
    }


# ---------------------------------------------------------------------------
# Walk-forward
# ---------------------------------------------------------------------------
def walk_forward(estimator, data: pd.DataFrame, features: list, target: str,
                 test_years, train_start=None, task: str = 'clf') -> pd.DataFrame:
    """Expanding-window walk-forward: for each year, fit on all rows before
    1 January of that year and predict that year.

    Returns one row per predicted day with ``y``, ``pred``, ``score`` and ``year``.
    ``score`` is P(up) for classifiers and the predicted return for regressors.
    """
    pieces = []
    for year in test_years:
        train = data.loc[train_start:f'{year - 1}-12-31']
        test = data.loc[f'{year}-01-01':f'{year}-12-31']
        if test.empty:
            continue
        model = clone(estimator).fit(train[features], train[target])
        if task == 'clf':
            score = model.predict_proba(test[features])[:, 1]
            pred = model.predict(test[features])
        else:
            pred = model.predict(test[features])
            score = pred
        pieces.append(pd.DataFrame({
            'y': test[target].to_numpy(), 'pred': pred, 'score': score,
            'year': year, 'train_mean': train[target].mean(),
        }, index=test.index))
    return pd.concat(pieces)


def score_predictions(preds: pd.DataFrame, task: str) -> dict:
    if task == 'clf':
        return classification_metrics(preds['y'], preds['pred'], preds['score'])
    # Benchmark is the expanding training mean used at each refit
    y, p, m = preds['y'].to_numpy(), preds['pred'].to_numpy(), preds['train_mean'].to_numpy()
    out = regression_metrics(y, p, 0.0)
    out['r2_oos'] = 1 - np.sum((y - p) ** 2) / np.sum((y - m) ** 2)
    return out


def score_by_year(preds: pd.DataFrame, task: str) -> pd.DataFrame:
    return pd.DataFrame({yr: score_predictions(g, task) for yr, g in preds.groupby('year')}).T


# ---------------------------------------------------------------------------
# Uncertainty and significance
# ---------------------------------------------------------------------------
def block_bootstrap_ci(preds: pd.DataFrame, metric, block: int = 20, n_boot: int = 2000,
                       alpha: float = 0.05, seed: int = 0):
    """Moving-block bootstrap CI for ``metric(preds_subset) -> float``.

    Blocks of consecutive days keep volatility clustering intact.
    """
    rng = np.random.default_rng(seed)
    n = len(preds)
    n_blocks = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        vals[b] = metric(preds.iloc[idx])
    return metric(preds), np.quantile(vals, alpha / 2), np.quantile(vals, 1 - alpha / 2)


def paired_block_bootstrap(preds_a: pd.DataFrame, preds_b: pd.DataFrame, metric, block: int = 20,
                           n_boot: int = 2000, alpha: float = 0.05, seed: int = 0):
    """CI for ``metric(a) - metric(b)``, resampling the same days for both models.

    Pairing removes the day-to-day noise the two models share, so the interval is
    much tighter than comparing two separate intervals.
    """
    assert preds_a.index.equals(preds_b.index)
    rng = np.random.default_rng(seed)
    n = len(preds_a)
    n_blocks = int(np.ceil(n / block))
    vals = np.empty(n_boot)
    for b in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        idx = (starts[:, None] + np.arange(block)).ravel()[:n]
        vals[b] = metric(preds_a.iloc[idx]) - metric(preds_b.iloc[idx])
    est = metric(preds_a) - metric(preds_b)
    return est, np.quantile(vals, alpha / 2), np.quantile(vals, 1 - alpha / 2)


def holm(pvalues) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(pvalues, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.maximum.accumulate((m - np.arange(m)) * p[order])
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def mcnemar_test(y_true, pred_a, pred_b) -> dict:
    """Exact McNemar test: do two classifiers differ in which days they get right?"""
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    a_right, b_right = pred_a == y_true, pred_b == y_true
    only_a, only_b = int(np.sum(a_right & ~b_right)), int(np.sum(~a_right & b_right))
    p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
    return {'only_a_right': only_a, 'only_b_right': only_b, 'p_value': p}


def diebold_mariano(y_true, pred_a, pred_b, loss: str = 'se', h: int = 1) -> dict:
    """Diebold-Mariano test with the Harvey et al. (1997) small-sample correction.

    Negative ``dm_stat`` means model A has lower loss than model B.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    lf = (lambda e: e ** 2) if loss == 'se' else np.abs
    d = lf(y_true - pred_a) - lf(y_true - pred_b)
    n, d_bar = len(d), d.mean()
    gamma = [np.sum((d[k:] - d_bar) * (d[:n - k] - d_bar)) / n for k in range(h)]
    var = (gamma[0] + 2 * sum(gamma[1:])) / n
    if var <= 0:  # identical forecasts: nothing to test
        return {'mean_loss_diff': d_bar, 'dm_stat': np.nan, 'p_value': np.nan}
    dm = d_bar / np.sqrt(var)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * stats.t.sf(abs(dm), df=n - 1)
    return {'mean_loss_diff': d_bar, 'dm_stat': dm, 'p_value': p}
