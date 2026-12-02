"""Pós-resultado: atribuição previsível? Qini e ATE com IPW (propensão LightGBM treinada no treino)."""
src = open("criteo.py").read(); exec(src.split("summ, pair, cur, ate")[0])
from sklearn.metrics import roc_auc_score
e = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=.05, min_child_samples=1000, random_state=1, verbose=-1).fit(X[a], t[a])
p = e.predict_proba(X[b])[:, 1]; v = t[b]; print("propensão AUC fora da amostra", round(roc_auc_score(v, p), 4), "quantis", np.quantile(p, [0, .001, .01, .5, .99, 1]).round(3))
p = np.clip(p, .01, .99); wi = np.where(v == 1, v.mean() / p, (1 - v.mean()) / (1 - p)); out, pr_ = [], []
for yn in ("visit", "conversion"):
    y = s[yn].to_numpy().astype(int); u = y[b]
    h = lambda k: np.average(u[v == k], weights=wi[v == k])
    print(yn, "ATE bruto p.p.", (u[v == 1].mean() - u[v == 0].mean()) * 100, "IPW", (h(1) - h(0)) * 100)
    K = {m: cells(np.ravel(MODELS[m][0](X[a], t[a], y[a], X[b], **DEFAULT[m]))) for m in MODELS if not any(q in m for q in ("tree", "forest"))}
    bs = {m: [] for m in K}; rng = np.random.default_rng(2)
    for r in range(200):
        wt = rng.poisson(1, len(u)) * wi
        for m in K: bs[m].append(qini(bcurve(*K[m], v, u, wt)) * 100)
    bs = {m: np.array(x) for m, x in bs.items()}
    for m in K:
        r = dict(outcome=yn, model=m, qini_raw=qini(bcurve(*K[m], v, u)) * 100, qini_ipw=qini(bcurve(*K[m], v, u, wi)) * 100, lo=np.quantile(bs[m], .025), hi=np.quantile(bs[m], .975))
        for nm in ("Response logit", "Response LightGBM"):
            D = bs[m] - bs[nm]; r[nm + " d"], r[nm + " lo"], r[nm + " hi"] = D.mean(), np.quantile(D, .025), np.quantile(D, .975)
        out.append(r)
pd.DataFrame(out).to_csv(TAB / "criteo_ipw.csv", index=False); pd.set_option("display.width", 250, "display.max_columns", 50); print(pd.DataFrame(out).round(4).to_string())
