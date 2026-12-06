"""One experiment: tune on validation, walk-forward on the development years,
then walk-forward on the test years once, with confidence intervals and
significance tests against the naive references.

Notebooks 02 and 03 both call ``run_experiment``. Only the feature list changes,
so every comparison uses the same splits, tuning and tests.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import (block_bootstrap_ci, classification_metrics, diebold_mariano,
                         mcnemar_test, regression_metrics, score_by_year,
                         score_predictions, walk_forward)
from .features import SPLITS, TARGET_RET, TARGET_UP, split

DEV_YEARS = range(2010, 2023)
TEST_YEARS = range(2023, 2027)
CLF_REFERENCE = 'Always up'
REG_REFERENCE = 'Train mean'
CLF_COLUMNS = ['accuracy', 'balanced_accuracy', 'mcc', 'roc_auc', 'f1_up', 'pct_pred_up']


def tune(models: dict, data: pd.DataFrame, features: list, task: str, splits: dict = SPLITS):
    """Fit every grid setting on train, score on val.

    Classifiers are chosen by validation ROC-AUC (independent of the 0.5 cut-off),
    regressors by validation RMSE. Returns the full table and the chosen estimators.
    """
    train, val = split(data, 'train', splits), split(data, 'val', splits)
    target = TARGET_UP if task == 'clf' else TARGET_RET
    rows, best = [], {}
    for name, (est, grid) in models.items():
        for params in grid:
            model = est.set_params(**params).fit(train[features], train[target])
            if task == 'clf':
                m = classification_metrics(val[target], model.predict(val[features]),
                                           model.predict_proba(val[features])[:, 1])
                key, better = m['roc_auc'], (lambda a, b: a > b)
            else:
                m = regression_metrics(val[target], model.predict(val[features]), train[target].mean())
                key, better = m['rmse'], (lambda a, b: a < b)
            rows.append({'model': name, 'params': str(params), **m})
            if name not in best or better(key, best[name][1]):
                best[name] = (params, key)
    chosen = {name: models[name][0].set_params(**p) for name, (p, _) in best.items()}
    return pd.DataFrame(rows), chosen, {n: p for n, (p, _) in best.items()}


def run_walk_forward(clf: dict, reg: dict, data: pd.DataFrame, features: list, years) -> dict:
    preds = {}
    for name, est in clf.items():
        preds[('clf', name)] = walk_forward(est, data, features, TARGET_UP, years, task='clf')
    for name, est in reg.items():
        preds[('reg', name)] = walk_forward(est, data, features, TARGET_RET, years, task='reg')
    return preds


def summarize(preds: dict):
    clf = pd.DataFrame({n: score_predictions(p, 'clf') for (t, n), p in preds.items() if t == 'clf'}).T
    reg = pd.DataFrame({n: score_predictions(p, 'reg') for (t, n), p in preds.items() if t == 'reg'}).T
    return clf[CLF_COLUMNS], reg


def balanced_accuracy_by_year(preds: dict) -> pd.DataFrame:
    by_year = pd.DataFrame({n: score_by_year(p, 'clf')['balanced_accuracy']
                            for (t, n), p in preds.items() if t == 'clf'})
    stats = pd.DataFrame({'years > 0.5': (by_year > 0.5).sum(),
                          'mean': by_year.mean(), 'std': by_year.std()}).T
    return pd.concat([by_year, stats])


def _fmt(est, lo, hi, scale=1.0, sign=False):
    f = '{:+.%df}' % (1 if scale == 100 else 3) if sign else '{:.3f}'
    return f'{f.format(scale * est)} [{f.format(scale * lo)}, {f.format(scale * hi)}]'


def test_intervals(preds: dict, seed: int = 0):
    """95% moving-block bootstrap intervals and paired tests against the naive references."""
    ref_clf = preds[('clf', CLF_REFERENCE)]['pred'].to_numpy()
    ref_reg = preds[('reg', REG_REFERENCE)]['pred'].to_numpy()

    def acc_gain(p):  # accuracy gain over "always up" on the same resampled days
        return np.mean(p['pred'] == p['y']) - np.mean(p['y'] == 1)

    clf, reg = {}, {}
    for (t, n), p in preds.items():
        if t == 'clf':
            ba = block_bootstrap_ci(p, lambda q: score_predictions(q, 'clf')['balanced_accuracy'], seed=seed)
            auc = block_bootstrap_ci(p, lambda q: score_predictions(q, 'clf')['roc_auc'], seed=seed)
            gain = block_bootstrap_ci(p, acc_gain, seed=seed)
            clf[n] = {
                'balanced_accuracy 95% CI': _fmt(*ba),
                'roc_auc 95% CI': _fmt(*auc),
                f'accuracy gain vs {CLF_REFERENCE.lower()} (pp)': _fmt(*gain, scale=100, sign=True),
                f'McNemar p vs {CLF_REFERENCE.lower()}': mcnemar_test(p['y'], p['pred'], ref_clf)['p_value'],
                '_ba': ba,
            }
        else:
            r2 = block_bootstrap_ci(p, lambda q: score_predictions(q, 'reg')['r2_oos'], seed=seed)
            dm = diebold_mariano(p['y'], p['pred'], ref_reg)
            reg[n] = {
                'r2_oos % (95% CI)': _fmt(*r2, scale=100, sign=True),
                f'DM stat vs {REG_REFERENCE.lower()}': dm['dm_stat'],
                'DM p': dm['p_value'],
            }
    clf = pd.DataFrame(clf).T
    ba = clf.pop('_ba')
    return clf, pd.DataFrame(reg).T, ba


def run_experiment(data: pd.DataFrame, features: list, clf_models: dict, reg_models: dict,
                   seed: int = 0, splits: dict = SPLITS, dev_years=DEV_YEARS,
                   test_years=TEST_YEARS) -> dict:
    """``splits``, ``dev_years`` and ``test_years`` default to the main protocol; the
    sentiment test passes its own (SENTIMENT_SPLITS, 2012, 2013). Walk-forward trains on
    every row of ``data`` before each test year, so ``data`` sets the first training day.
    """
    tuning_clf, best_clf, params_clf = tune(clf_models, data, features, 'clf', splits)
    tuning_reg, best_reg, params_reg = tune(reg_models, data, features, 'reg', splits)
    dev = run_walk_forward(best_clf, best_reg, data, features, dev_years)
    test = run_walk_forward(best_clf, best_reg, data, features, test_years)
    dev_clf, dev_reg = summarize(dev)
    test_clf, test_reg = summarize(test)
    ci_clf, ci_reg, ba_ci = test_intervals(test, seed=seed)
    return {
        'tuning': pd.concat([tuning_clf.assign(task='direction'), tuning_reg.assign(task='return')]),
        'params': {'clf': params_clf, 'reg': params_reg},
        'val_best': (tuning_clf.loc[tuning_clf.groupby('model', sort=False)['roc_auc'].idxmax()]
                     .set_index('model')[CLF_COLUMNS]),
        'dev_preds': dev, 'dev_clf': dev_clf, 'dev_reg': dev_reg,
        'dev_by_year': balanced_accuracy_by_year(dev),
        'test_preds': test, 'test_clf': test_clf, 'test_reg': test_reg,
        'test_ci_clf': ci_clf, 'test_ci_reg': ci_reg, 'test_ba_ci': ba_ci,
    }


def save_results(res: dict, results_dir: Path, prefix: str) -> None:
    res['tuning'].to_csv(results_dir / f'{prefix}_tuning.csv', index=False)
    pd.concat({'direction': res['dev_clf'], 'return': res['dev_reg']}, names=['task', 'model']) \
      .to_csv(results_dir / f'{prefix}_walkforward_dev.csv')
    res['dev_by_year'].to_csv(results_dir / f'{prefix}_walkforward_dev_by_year.csv')
    pd.concat({'direction': res['test_clf'].join(res['test_ci_clf']),
               'return': res['test_reg'].join(res['test_ci_reg'])}, names=['task', 'model']) \
      .to_csv(results_dir / f'{prefix}_test_metrics.csv')
    pd.concat({f'{t}|{n}': p for (t, n), p in res['test_preds'].items()}, names=['model', 'date']) \
      .to_csv(results_dir / f'{prefix}_test_predictions.csv')
