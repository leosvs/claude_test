"""Etapas 5-7 (desenvolvimento): modelos, baselines e Qini out-of-fold. Só treino."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, time
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from causalml.inference.tree import UpliftRandomForestClassifier, UpliftTreeClassifier
from econml.grf import CausalForest
from common import *
REPS, FOLDS, B = 5, 5, 500
d = contrast(load_train(), "any").reset_index(drop=True)
X = pd.get_dummies(d[["recency", "log_history", "mens", "womens", "newbie", "zip_code", "channel"]],
                   drop_first=True, dtype=float).to_numpy()
w = d.t.to_numpy().astype(int); n = len(d)
lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000))
gb = lambda: LGBMClassifier(n_estimators=80, learning_rate=.05, num_leaves=8, min_child_samples=200,
                            reg_lambda=10, random_state=42, verbose=-1, n_jobs=4)
pr = lambda m, x: m.predict_proba(x)[:, 1]
def s_x(x, t, inter):
    t = np.broadcast_to(np.reshape(t, (-1, 1)), (len(x), 1)).astype(float)
    return np.hstack([x, t, x * t]) if inter else np.hstack([x, t])
def s_learn(mk, inter):
    def f(x, t, y, z):
        m = mk().fit(s_x(x, t, inter), y); return pr(m, s_x(z, 1, inter)) - pr(m, s_x(z, 0, inter))
    return f
def t_learn(mk):
    def f(x, t, y, z):
        return pr(mk().fit(x[t == 1], y[t == 1]), z) - pr(mk().fit(x[t == 0], y[t == 0]), z)
    return f
def resp(mk): return lambda x, t, y, z: pr(mk().fit(x, y), z)
def g(t): return np.where(t == 1, "t", "c")
def utree(x, t, y, z):
    m = UpliftTreeClassifier(max_depth=4, min_samples_leaf=500, min_samples_treatment=150,
                             evaluationFunction="KL", control_name="c", random_state=42)
    m.fit(x, g(t), y); p = m.predict(z); return p[:, 1] - p[:, 0]
def urf(x, t, y, z):
    m = UpliftRandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=300,
        min_samples_treatment=100, evaluationFunction="KL", control_name="c", random_state=42, n_jobs=-1)
    m.fit(x, g(t), y); return m.predict(z).ravel()
def cf(x, t, y, z):
    # RCT: tratamento centrado na proporção conhecida (2/3) e outcome na média do treino
    return CausalForest(n_estimators=200, min_samples_leaf=200, max_depth=6, random_state=42, n_jobs=-1
                        ).fit(x, t - t.mean(), y - y.mean()).predict(z).ravel()
MODELS = {"S-learner logit": s_learn(lr, True), "S-learner LightGBM": s_learn(gb, False),
          "T-learner logit": t_learn(lr), "T-learner LightGBM": t_learn(gb),
          "Uplift tree (KL)": utree, "Uplift random forest (KL)": urf, "Causal forest": cf,
          "Response logit": resp(lr), "Response LightGBM": resp(gb)}
GRID = np.linspace(0, 1, 101)
def curve(s, y, w, cnt=None):
    """Curva de ganho na grade; cnt = pesos inteiros do bootstrap. Empates: bloco interpolado."""
    c = np.ones(len(s)) if cnt is None else cnt
    o = np.argsort(-s, kind="stable"); s, y, w, c = s[o], y[o], w[o], c[o]
    end = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    N, nt, yt, yc = (np.r_[0, np.cumsum(v)[end]] for v in (c, c * w, c * w * y, c * (1 - w) * y))
    nc = N - nt; q = N / N[-1]
    at = lambda v: np.interp(GRID, q, v)
    NT, NC, YT, YC = at(nt), at(nc), at(yt), at(yc)
    up = np.divide(YT, NT, out=np.zeros_like(YT), where=NT > 0) - np.divide(YC, NC, out=np.zeros_like(YC), where=NC > 0)
    return up * GRID
def area(g): return np.trapezoid(g, GRID)
def qini(g): return area(g) - g[-1] / 2
summ, pair, curves, oof_all, repq = [], [], [], {}, []
for yname in ["visit", "conversion"]:
    y = d[yname].to_numpy().astype(int); strat = d.segment.astype(str) + "_" + d[yname].astype(str)
    sc = {m: np.zeros((REPS, n)) for m in MODELS}
    for r in range(REPS):
        for a, b in StratifiedKFold(FOLDS, shuffle=True, random_state=100 + r).split(X, strat):
            for m, f in MODELS.items(): sc[m][r, b] = f(X[a], w[a], y[a].copy(), X[b])
        print(yname, "rep", r, time.strftime("%X"), flush=True)
    rank = {}
    for m in MODELS:
        for r in range(REPS): repq.append(dict(outcome=yname, model=m, rep=r, qini=qini(curve(sc[m][r], y, w)) * 100))
        rank[m] = sc[m].mean(0)
        oof_all[f"{yname}|{m}"] = rank[m]
    rng = np.random.default_rng(42); bs = {m: np.zeros((B, 101)) for m in MODELS}
    for k in range(B):
        c = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for m in MODELS: bs[m][k] = curve(rank[m], y, w, c)
    for m in MODELS:
        g0 = curve(rank[m], y, w); qb = np.array([qini(v) for v in bs[m]]) * 100
        ab = np.array([area(v) for v in bs[m]]) * 100
        rs = [x["qini"] for x in repq if x["outcome"] == yname and x["model"] == m]
        row = dict(outcome=yname, model=m, qini=qini(g0) * 100, qini_lo=np.quantile(qb, .025), qini_hi=np.quantile(qb, .975),
                   auuc=area(g0) * 100, auuc_lo=np.quantile(ab, .025), auuc_hi=np.quantile(ab, .975),
                   rep_mean=np.mean(rs), rep_sd=np.std(rs, ddof=1))
        for q in (10, 30, 50): row[f"gain{q}"] = g0[q] * 100
        summ.append(row)
        db = qb - np.array([qini(v) for v in bs["Response logit"]]) * 100
        if m != "Response logit":
            pair.append(dict(outcome=yname, model=m, diff=row["qini"] - qini(curve(rank["Response logit"], y, w)) * 100,
                             lo=np.quantile(db, .025), hi=np.quantile(db, .975)))
        lo, hi = np.quantile(bs[m], [.025, .975], axis=0)
        curves += [dict(outcome=yname, model=m, q=q, gain=a * 100, lo=l * 100, hi=h * 100, random=q * g0[-1] * 100)
                   for q, a, l, h in zip(GRID, g0, lo, hi)]
summ, pair = pd.DataFrame(summ), pd.DataFrame(pair)
summ.to_csv(TAB / "step7_qini_auuc.csv", index=False); pair.to_csv(TAB / "step7_vs_response.csv", index=False)
pd.DataFrame(curves).to_csv(TAB / "step7_curves.csv", index=False); pd.DataFrame(repq).to_csv(TAB / "step7_reps.csv", index=False)
pd.DataFrame(oof_all).assign(row_id=d.row_id, t=w, visit=d.visit, conversion=d.conversion).to_parquet(ROOT / "data/processed/oof_scores.parquet")
pd.set_option("display.width", 250, "display.max_columns", 50)
print(summ.round(4).to_string()); print("\nvs Response logit\n", pair.round(4).to_string())
# conferência da implementação: score constante deve dar Qini 0
print("Qini de score constante:", round(qini(curve(np.zeros(n), y, w)), 10))
