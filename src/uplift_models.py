import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from causalml.inference.tree import UpliftRandomForestClassifier, UpliftTreeClassifier
from econml.grf import CausalForest
FEATS = ["recency", "log_history", "mens", "womens", "newbie", "zip_code", "channel"]
def design(d): return pd.get_dummies(d[FEATS], drop_first=True, dtype=float)
pr = lambda m, x: m.predict_proba(x)[:, 1]
g = lambda t: np.where(t == 1, "t", "c")
def lr(C=.1): return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
def gb(n=80, leaves=8, mcs=200): return LGBMClassifier(n_estimators=n, learning_rate=.05, num_leaves=leaves,
        min_child_samples=mcs, reg_lambda=10, random_state=42, verbose=-1, n_jobs=4)
def sx(x, t, inter):
    t = np.broadcast_to(np.reshape(t, (-1, 1)), (len(x), 1)).astype(float)
    return np.hstack([x, t, x * t]) if inter else np.hstack([x, t])
def S(mk, inter):
    def f(x, t, y, z, **k):
        m = mk(**k).fit(sx(x, t, inter), y); return pr(m, sx(z, 1, inter)) - pr(m, sx(z, 0, inter))
    return f
def T(mk): return lambda x, t, y, z, **k: pr(mk(**k).fit(x[t == 1], y[t == 1]), z) - pr(mk(**k).fit(x[t == 0], y[t == 0]), z)
def R(mk): return lambda x, t, y, z, **k: pr(mk(**k).fit(x, y), z)
def tree(x, t, y, z, depth=4, leaf=500):
    m = UpliftTreeClassifier(max_depth=depth, min_samples_leaf=leaf, min_samples_treatment=leaf // 4,
                             evaluationFunction="KL", control_name="c", random_state=42)
    m.fit(x, g(t), y.copy()); p = m.predict(z); return p[:, 1] - p[:, 0]
def urf(x, t, y, z, depth=5, leaf=300):
    m = UpliftRandomForestClassifier(n_estimators=100, max_depth=depth, min_samples_leaf=leaf, min_samples_treatment=leaf // 3,
                                     evaluationFunction="KL", control_name="c", random_state=42, n_jobs=-1)
    m.fit(x, g(t), y.copy()); return m.predict(z).ravel()
def cf(x, t, y, z, depth=6, leaf=200):
    return CausalForest(n_estimators=200, min_samples_leaf=leaf, max_depth=depth, random_state=42, n_jobs=-1
                        ).fit(x, t - t.mean(), y - y.mean()).predict(z).ravel()
GL = [dict(C=c) for c in (.001, .01, .1, 1)]
GB = [dict(n=a, leaves=b, mcs=c) for a, b, c in ((40, 4, 500), (80, 4, 500), (80, 8, 200), (150, 8, 500), (150, 15, 200))]
GT = [dict(depth=a, leaf=b) for a, b in ((2, 2000), (3, 1000), (3, 2000), (4, 500), (5, 1000))]
MODELS = {"S-learner logit": (S(lr, True), GL), "S-learner LightGBM": (S(gb, False), GB), "T-learner logit": (T(lr), GL),
          "T-learner LightGBM": (T(gb), GB), "Uplift tree (KL)": (tree, GT), "Uplift random forest (KL)": (urf, GT),
          "Causal forest": (cf, GT), "Response logit": (R(lr), GL), "Response LightGBM": (R(gb), GB)}
DEFAULT = {k: (dict(C=.1) if "logit" in k else dict(n=80, leaves=8, mcs=200) if "LightGBM" in k else
               dict(depth=4, leaf=500) if "tree" in k else dict(depth=5, leaf=300) if "random" in k else dict(depth=6, leaf=200)) for k in MODELS}
GRID = np.linspace(0, 1, 101)
def curve(s, y, w, c=None):
    c = np.ones(len(s)) if c is None else c
    o = np.argsort(-s, kind="stable"); s, y, w, c = s[o], y[o], w[o], c[o]
    end = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    N, nt, yt, yc = (np.r_[0, np.cumsum(v)[end]] for v in (c, c * w, c * w * y, c * (1 - w) * y))
    q = N / N[-1]; NT, NN, YT, YC = (np.interp(GRID, q, v) for v in (nt, N, yt, yc)); NC = NN - NT
    dv = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    return (dv(YT, NT) - dv(YC, NC)) * GRID
area = lambda v: np.trapezoid(v, GRID)
qini = lambda v: area(v) - v[-1] / 2
