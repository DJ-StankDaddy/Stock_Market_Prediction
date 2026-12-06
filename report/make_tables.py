"""Build the LaTeX result tables for report.tex from the CSVs in results/.

Run from the repo root:  .venv/bin/python report/make_tables.py
"""
from pathlib import Path
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / 'results'
OUT = ROOT / 'report' / 'tables'
OUT.mkdir(parents=True, exist_ok=True)

SETUPS = {'open_to_close': 'Open-to-close (SPY)', 'close_to_close': r'Close-to-close (\textasciicircum GSPC)'}


def ci(s: str) -> str:
    """'0.502 [0.469, 0.529]' -> '0.502 {\\footnotesize[0.469, 0.529]}', with real minus signs."""
    s = s.replace('−', '-')
    m = re.match(r'\s*([+\-]?[\d.]+)\s*\[([^\]]+)\]', s)
    if not m:
        return s
    pt, iv = m.group(1), m.group(2)
    fix = lambda x: re.sub(r'(?<![\de])-', '$-$', x)
    return f'{fix(pt)} {{\\footnotesize[{fix(iv)}]}}'


def p(x) -> str:
    if pd.isna(x):
        return '--'
    return '$<$0.001' if x < 0.001 else f'{x:.3f}'


def num(x, fmt='{:.3f}') -> str:
    if pd.isna(x):
        return '--'
    return fmt.format(x).replace('-', '$-$')


# Table 1: direction baselines on the test years
rows = []
for key, name in SETUPS.items():
    m = pd.read_csv(RES / f'baseline_{key}_test_metrics.csv')
    d = m[m.task == 'direction']
    rows.append(rf'\multicolumn{{5}}{{l}}{{\textit{{{name}}}}} \\')
    for _, r in d.iterrows():
        rows.append(f"\\quad {r.model} & {ci(r['balanced_accuracy 95% CI'])} & {ci(r['roc_auc 95% CI'])} "
                    f"& {num(r.mcc)} & {p(r['McNemar p vs always up'])} \\\\")
    rows.append(r'\addlinespace')
(OUT / 'baseline_direction.tex').write_text('\n'.join([
    r'\begin{tabular}{lcccc}', r'\toprule',
    r'Model & Balanced acc. [95\% CI] & ROC-AUC [95\% CI] & MCC & McNemar $p$ \\',
    r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}']))

# Table 2: return baselines on the test years
rows = []
for key, name in SETUPS.items():
    m = pd.read_csv(RES / f'baseline_{key}_test_metrics.csv')
    d = m[m.task == 'return']
    rows.append(rf'\multicolumn{{6}}{{l}}{{\textit{{{name}}}}} \\')
    for _, r in d.iterrows():
        r2 = '0.0 (reference)' if r.model == 'Train mean' else ci(r['r2_oos % (95% CI)'])
        rows.append(f"\\quad {r.model} & {num(r.rmse * 100, '{:.3f}')} & {num(r.mae * 100, '{:.3f}')} & {r2} "
                    f"& {num(r.directional_accuracy)} & {p(r['DM p'])} \\\\")
    rows.append(r'\addlinespace')
(OUT / 'baseline_return.tex').write_text('\n'.join([
    r'\begin{tabular}{lccccc}', r'\toprule',
    r'Model & RMSE (\%) & MAE (\%) & $R^2_{\text{oos}}$ (\%) [95\% CI] & Dir.\ acc. & DM $p$ \\',
    r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}']))

# Table 3: weather vs. price-only, all 24 paired comparisons
w = pd.read_csv(RES / 'weather_vs_price_only.csv', index_col=0)
rows = []
labels = {
    'open_to_close / anomaly': 'Open-to-close, anomalies (primary)',
    'open_to_close / raw': 'Open-to-close, raw',
    'close_to_close / anomaly': 'Close-to-close, anomalies',
    'close_to_close / raw': 'Close-to-close, raw',
}
for key, name in labels.items():
    d = w.loc[[key]]
    rows.append(rf'\multicolumn{{7}}{{l}}{{\textit{{{name}}}}} \\')
    for _, r in d.iterrows():
        task = 'Dir.' if r.task == 'direction' else 'Ret.'
        metric = 'BA' if r.task == 'direction' else r'$R^2_{\text{oos}}$'
        rows.append(f"\\quad {task} & {r.model} & {metric} & {num(r['price-only'], '{:.4f}')} "
                    f"& {num(r['with weather'], '{:.4f}')} & {ci(r['Δ [95% CI]'])} & {p(r['p (Holm)'])} \\\\")
    rows.append(r'\addlinespace')
(OUT / 'weather_comparison.tex').write_text('\n'.join([
    r'\begin{tabular}{lllcccc}', r'\toprule',
    r'Task & Model & Metric & Price only & + Weather & $\Delta$ [95\% CI] & Holm $p$ \\',
    r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}']))

# Table 4: classic correlation test
c = pd.read_csv(RES / 'weather_classic_correlations.csv', index_col=[0, 1])
names = {'w_cldc_anom': 'Cloud cover', 'w_prcp': 'Precipitation', 'w_pres_anom': 'Pressure',
         'w_rhum_anom': 'Humidity', 'w_temp_anom': 'Temperature', 'w_wspd_anom': 'Wind speed'}
rows = []
for key, name in SETUPS.items():
    rows.append(rf'\multicolumn{{4}}{{l}}{{\textit{{{name}}}}} \\')
    for var, r in c.loc[key].iterrows():
        rows.append(f"\\quad {names.get(var, var)} & {ci(r.train)} & {ci(r.val)} & {ci(r.test)} \\\\")
    rows.append(r'\addlinespace')
(OUT / 'correlations.tex').write_text('\n'.join([
    r'\begin{tabular}{lccc}', r'\toprule',
    r'Variable & Train (2005--2019) & Validation (2020--2022) & Test (2023--2026) \\',
    r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}']))

# Table 5: sentiment timing check (the same-day leak)
t = pd.read_csv(RES / 'sentiment_timing_correlations.csv', index_col=[0, 1])
timing = {'same calendar day (leaks)': 'Same calendar day (leaks)',
          'before the model runs (used here)': 'Before the model runs (used here)',
          'previous day': 'Previous day'}
rows = []
for label, name in timing.items():
    cells = []
    for key in SETUPS:
        r = t.loc[(key, label)]
        cells.append(ci(f"{float(r['Spearman r']):+.3f} {r['95% CI']}"))
    rows.append(f"{name} & {' & '.join(cells)} \\\\")
(OUT / 'sentiment_timing.tex').write_text('\n'.join([
    r'\begin{tabular}{lcc}', r'\toprule',
    r'News used & Open-to-close & Close-to-close \\',
    r'\midrule', *rows, r'\bottomrule', r'\end{tabular}']))

# Table 6: sentiment vs. price-only, 12 paired comparisons on 2013
w = pd.read_csv(RES / 'sentiment_vs_price_only.csv', index_col=0)
rows = []
for key, name in SETUPS.items():
    d = w.loc[[key]]
    label = name + (', primary' if key == 'open_to_close' else '')
    rows.append(rf'\multicolumn{{7}}{{l}}{{\textit{{{label}}}}} \\')
    for _, r in d.iterrows():
        task = 'Dir.' if r.task == 'direction' else 'Ret.'
        metric = 'BA' if r.task == 'direction' else r'$R^2_{\text{oos}}$'
        rows.append(f"\\quad {task} & {r.model} & {metric} & {num(r['price-only'], '{:.4f}')} "
                    f"& {num(r['with sentiment'], '{:.4f}')} & {ci(r['Δ [95% CI]'])} & {p(r['p (Holm)'])} \\\\")
    rows.append(r'\addlinespace')
(OUT / 'sentiment_comparison.tex').write_text('\n'.join([
    r'\begin{tabular}{lllcccc}', r'\toprule',
    r'Task & Model & Metric & Price only & + Sentiment & $\Delta$ [95\% CI] & Holm $p$ \\',
    r'\midrule', *rows[:-1], r'\bottomrule', r'\end{tabular}']))

print('wrote', sorted(x.name for x in OUT.glob('*.tex')))
