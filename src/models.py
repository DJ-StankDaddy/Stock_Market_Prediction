"""Model definitions shared by the notebooks: naive baselines plus the learned
models and their tuning grids.

Every learned model starts with a median imputer, fit on training rows only at each
refit. Price features have no missing values, so for price-only models the imputer
changes nothing; weather features have a few gaps (0-2%).
"""
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from .evaluation import LagRegressor, LagSignClassifier, ZeroRegressor

SEED = 42
LEARNED = ['Logistic', 'Random Forest', 'XGBoost']   # direction
LEARNED_REG = ['Ridge', 'Random Forest', 'XGBoost']  # returns


def _imp():
    return SimpleImputer(strategy='median')


def learned_clf(seed: int = SEED) -> dict:
    return {
        'Logistic': (make_pipeline(_imp(), StandardScaler(), LogisticRegression(max_iter=2000)),
                     ParameterGrid({'logisticregression__C': [0.001, 0.01, 0.1, 1.0]})),
        'Random Forest': (make_pipeline(_imp(), RandomForestClassifier(
                              n_estimators=300, max_features='sqrt', n_jobs=-1, random_state=seed)),
                          ParameterGrid({'randomforestclassifier__max_depth': [3, 5, 8],
                                         'randomforestclassifier__min_samples_leaf': [20, 50]})),
        'XGBoost': (make_pipeline(_imp(), XGBClassifier(
                        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed)),
                    ParameterGrid({'xgbclassifier__max_depth': [2, 3],
                                   'xgbclassifier__n_estimators': [100, 300],
                                   'xgbclassifier__learning_rate': [0.02, 0.05]})),
    }


def learned_reg(seed: int = SEED) -> dict:
    return {
        'Ridge': (make_pipeline(_imp(), StandardScaler(), Ridge()),
                  ParameterGrid({'ridge__alpha': [1, 10, 100, 1000]})),
        'Random Forest': (make_pipeline(_imp(), RandomForestRegressor(
                              n_estimators=300, max_features='sqrt', n_jobs=-1, random_state=seed)),
                          ParameterGrid({'randomforestregressor__max_depth': [3, 5, 8],
                                         'randomforestregressor__min_samples_leaf': [20, 50]})),
        'XGBoost': (make_pipeline(_imp(), XGBRegressor(
                        subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=seed)),
                    ParameterGrid({'xgbregressor__max_depth': [2, 3],
                                   'xgbregressor__n_estimators': [100, 300],
                                   'xgbregressor__learning_rate': [0.02, 0.05]})),
    }


def naive_models(setup: str):
    """Naive baselines. "Yesterday" is yesterday's return of the same kind as the target."""
    # most_frequent gives a constant score of 1: with 'prior' the score is the training
    # up-rate, which shifts slightly at each yearly refit and fakes an AUC != 0.5
    clf = {'Always up': (DummyClassifier(strategy='most_frequent'), [{}])}
    reg = {'Zero': (ZeroRegressor(), [{}]),
           'Train mean': (DummyRegressor(strategy='mean'), [{}])}
    if setup == 'open_to_close':
        clf['Persistence'] = (LagSignClassifier(sign=1, lag_col='oc_ret'), [{}])
        clf['Mean reversion'] = (LagSignClassifier(sign=-1, lag_col='oc_ret'), [{}])
        clf['Gap continuation'] = (LagSignClassifier(sign=1, lag_col='gap'), [{}])
        clf['Gap reversal'] = (LagSignClassifier(sign=-1, lag_col='gap'), [{}])
        reg['Yesterday'] = (LagRegressor(lag_col='oc_ret'), [{}])
    else:
        clf['Persistence'] = (LagSignClassifier(sign=1), [{}])
        clf['Mean reversion'] = (LagSignClassifier(sign=-1), [{}])
        reg['Yesterday'] = (LagRegressor(lag_col='ret_lag1'), [{}])
    return clf, reg


def models_for(setup: str, naive: bool = True, seed: int = SEED):
    clf, reg = naive_models(setup) if naive else ({}, {})
    return {**clf, **learned_clf(seed)}, {**reg, **learned_reg(seed)}
