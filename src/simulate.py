import sys, itertools, time, os
os.environ["OMP_NUM_THREADS"] = "1"
from joblib import Parallel, delayed
from common import *; from uplift_models import *
from scipy.special import expit; from scipy.optimize import brentq
C_ = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "segment"]
raw = pd.concat([pd.read_parquet(ROOT / f"data/processed/{s}.parquet", columns=C_) for s in ("train", "test")], ignore_index=True)
raw["log_history"] = np.log(raw.history); Xd = design(raw); X = Xd.to_numpy(); tr = load_train(); tc = tr[tr.segment == "No E-Mail"]
m0 = lr().fit(design(tc)[Xd.columns].to_numpy(), tc.visit); std = lambda v: (v - v.mean()) / v.std()
b = std(m0.decision_function(X)); D = Xd
def resid(v): v = std(v); return std(v - (v * b).mean() * b)
wo, me, rec, nb = (D[c].to_numpy() for c in ("womens", "mens", "recency", "newbie"))
web = D["channel_Web"].to_numpy(); lh = D["log_history"].to_numpy()
E = {"linear": resid(.8 * std(wo) - .5 * std(me) + .6 * std(rec) + .4 * std(web) - .3 * std(lh)),
     "nonlinear": resid(1.5 * wo * (rec > 6) + 1.0 * nb * web - 1.2 * me * (lh > 5.5) + .8 * ((rec >= 3) & (rec <= 5)))}
def truth(form, cv, rho, rate):
    h = std(rho * b + np.sqrt(1 - rho**2) * E[form])
    a = brentq(lambda a: expit(a + .6 * b).mean() - rate, -15, 5); p0 = expit(a + .6 * b)
    p1 = np.clip(p0 + .5 * rate * (1 + cv * h), 0, 1); return p0, p1, p1 - p0
GB1 = lambda: LGBMClassifier(n_estimators=80, learning_rate=.05, num_leaves=8, min_child_samples=200, reg_lambda=10, random_state=42, verbose=-1, n_jobs=1)
FIT = {"S logit": S(lambda: lr(.1), True), "R logit": R(lambda: lr(.1)), "S lgbm": S(GB1, False), "R lgbm": R(GB1)}
def tcurve(s, tau):
    o = np.argsort(-s, kind="stable"); s, t = s[o], tau[o]; end = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    return np.interp(GRID, np.r_[0, (end + 1) / len(s)], np.r_[0, np.cumsum(t)[end] / len(s)])
def job(form, cv, rho, rate, n, rep):
    p0, p1, tau = truth(form, cv, rho, rate); r = np.random.default_rng([rep, n, int(rate * 1e4), int(cv * 100), int(rho * 100) + 100, form == "linear"])
    i = r.integers(0, len(X), n); w = r.binomial(1, 2 / 3, n); y = r.binomial(1, np.where(w, p1[i], p0[i])); ate = tau.mean(); out = []
    rows = {"oracle": tau}
    if min(y[w == 1].sum(), y[w == 0].sum()) >= 3: rows.update({m: f(X[i], w, y, X) for m, f in FIT.items()})
    for m, s in rows.items():
        g_ = tcurve(s, tau) / ate
        out.append(dict(form=form, cv=cv, rho=rho, rate=rate, n=n, rep=rep, model=m, qini=qini(g_), **{f"g{q}": g_[q] for q in (10, 20, 30, 50)},
                        **{f"profit{c}": (g_ - c * GRID).max() for c in (.5, 1, 1.5)}, real_rho=np.corrcoef(tau, p0)[0, 1], real_cv=tau.std() / ate, neg=(tau < 0).mean()))
    return out
if __name__ == "__main__":
    import simulate; job = simulate.job
    cells = [(f, cv, rho, rt, n) for f in E for cv in (0, .25, .5, 1) for rho in (([0.] if cv == 0 else [-.5, 0., .5, .9])) for rt in (.005, .05, .15) for n in (5000, 20000, 45000, 200000)]
    reps = range(1) if "smoke" in sys.argv else range(20)
    if "smoke" in sys.argv: cells = [c for c in cells if c[4] in (5000, 45000) and c[1] in (0, 1) and c[2] in (0, .9)]
    z = time.time(); R_ = Parallel(n_jobs=6)(delayed(job)(*c, r) for c in cells for r in reps)
    T_ = pd.DataFrame([x for q in R_ for x in q]); print(len(cells), "celulas", len(T_), "linhas", round(time.time() - z), "s")
    if "smoke" in sys.argv: print(T_[T_.model.isin(["oracle", "S logit", "R logit"])].pivot_table(index=["form", "cv", "rho", "rate", "n"], columns="model", values="qini").round(3)); print(T_.groupby(["cv", "rho", "rate"])[["real_cv", "real_rho", "neg"]].mean().round(2))
    else: T_.to_parquet(ROOT / "results/simulation.parquet")
