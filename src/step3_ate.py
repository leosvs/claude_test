"""Etapa 3: efeito médio, só no treino."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm
from common import *
d0 = load_train(); rows = []; boot = []
rng = np.random.default_rng(42); B = 5000
for name in CONTRASTS:
    d = contrast(d0, name)
    X = pd.get_dummies(d[["recency", "log_history", "mens", "womens", "newbie", "zip_code", "channel"]],
                       drop_first=True, dtype=float)
    X = X - X.mean()
    D = pd.concat([d[["t"]], X, X.mul(d.t, axis=0).add_suffix(":t")], axis=1)
    D.insert(0, "const", 1.0)
    for y in OUTCOMES:
        r = diff(d, y); r["p"] = 2 * norm.sf(abs(r["effect"] / r["se"]))
        # lift relativo: IC pelo método delta em log(razão)
        vt, vc = (d.loc[d.t == k, y].var() for k in (1, 0))
        s = np.sqrt(vt / r["n_t"] / r["mean_t"]**2 + vc / r["n_c"] / r["mean_c"]**2)
        R = r["mean_t"] / r["mean_c"]
        r.update(lift=R - 1, lift_lo=R * np.exp(-1.96 * s) - 1, lift_hi=R * np.exp(1.96 * s) - 1)
        m = sm.OLS(d[y], D).fit(cov_type="HC3"); ci = m.conf_int().loc["t"]
        r.update(adj=m.params["t"], adj_se=m.bse["t"], adj_lo=ci[0], adj_hi=ci[1])
        rows.append(dict(contrast=name, outcome=y, **r))
    a, b = (d.loc[d.t == k, "spend"].to_numpy() for k in (1, 0))
    bs = np.array([rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(B)])
    boot.append(dict(contrast=name, effect=a.mean() - b.mean(), boot_lo=np.quantile(bs, .025),
                     boot_hi=np.quantile(bs, .975), B=B))
res, bo = pd.DataFrame(rows), pd.DataFrame(boot)
res.to_csv(TAB / "step3_ate.csv", index=False); bo.to_csv(TAB / "step3_spend_bootstrap.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 50)
print("Treino, n =", len(d0)); print(res.round(5).T.to_string()); print("\nBootstrap gasto\n", bo.round(4))
