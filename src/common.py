from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "results/tables"
OUTCOMES = ["conversion", "visit", "spend"]
CONTRASTS = {"any": ["Mens E-Mail", "Womens E-Mail"],
             "mens": ["Mens E-Mail"], "womens": ["Womens E-Mail"]}
def load_train():
    d = pd.read_parquet(ROOT / "data/processed/train.parquet")
    d["log_history"] = np.log(d.history)
    return d
def contrast(d, name):
    d = d[(d.segment == "No E-Mail") | d.segment.isin(CONTRASTS[name])].copy()
    d["t"] = (d.segment != "No E-Mail").astype(float)
    return d
def diff(d, y):
    a, b = d.loc[d.t == 1, y], d.loc[d.t == 0, y]
    e = a.mean() - b.mean()
    se = np.sqrt(a.var() / len(a) + b.var() / len(b))
    return dict(n_t=len(a), n_c=len(b), mean_t=a.mean(), mean_c=b.mean(),
                effect=e, se=se, lo=e - 1.96 * se, hi=e + 1.96 * se)
