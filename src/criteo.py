import time
from scipy.stats import binomtest
from common import *; from uplift_models import *
F = [f"f{i}" for i in range(12)]
d = pd.read_csv(ROOT / "data/raw/criteo.csv.gz", usecols=F + ["treatment", "conversion", "visit"],
                dtype={**{f: "float32" for f in F}, "treatment": "int8", "conversion": "int8", "visit": "int8"})
N = len(d); rate = d.treatment.mean(); print("linhas", N, "tratados", rate, flush=True)
smd = pd.Series({f: (d.loc[d.treatment == 1, f].mean() - d.loc[d.treatment == 0, f].mean()) / np.sqrt((d.loc[d.treatment == 1, f].var() + d.loc[d.treatment == 0, f].var()) / 2) for f in F})
print("SMD\n", smd.round(4).to_dict(), "\nSRM vs 0.85 p =", binomtest(int(d.treatment.sum()), N, .85).pvalue); smd.to_csv(TAB / "criteo_smd.csv")
i = np.random.default_rng(42).permutation(N)[:5_000_000]; s = d.iloc[i].reset_index(drop=True); del d
X = s[F].to_numpy(); t = s.treatment.to_numpy().astype(int); a, b = slice(0, 2_000_000), slice(2_000_000, None); aS = slice(0, 500_000)
def cells(sc):
    e = np.unique(np.quantile(sc, np.linspace(0, 1, 1001)))
    return len(e) - np.clip(np.searchsorted(e, sc, "right"), 1, len(e)), len(e) + 1
def bcurve(k, K, t, y, wt=None):
    c = np.bincount(k * 4 + 2 * t + y, weights=wt, minlength=K * 4).reshape(K, 4)
    cs = np.vstack([np.zeros(4), np.cumsum(c, 0)]); n = cs.sum(1); q = n / n[-1]
    nt, yt, nc, yc = (np.interp(GRID, q, v) for v in (cs[:, 2] + cs[:, 3], cs[:, 3], cs[:, 0] + cs[:, 1], cs[:, 1]))
    dv = lambda p, r: np.divide(p, r, out=np.zeros_like(p), where=r > 0)
    return (dv(yt, nt) - dv(yc, nc)) * GRID
summ, pair, cur, ate = [], [], [], []; B = 200
for yn in ("visit", "conversion"):
    y = s[yn].to_numpy().astype(int); u, v = y[b], t[b]
    for nm, sl in (("train", a), ("test", b)):
        p, q = y[sl][t[sl] == 1], y[sl][t[sl] == 0]; e = p.mean() - q.mean(); se = np.sqrt(p.var() / len(p) + q.var() / len(q))
        ate.append(dict(outcome=yn, sample=nm, mean_t=p.mean(), mean_c=q.mean(), effect=e, lo=e - 1.96 * se, hi=e + 1.96 * se))
    K = {}
    for m, (f, _) in MODELS.items():
        z0 = time.time(); sl = aS if any(x in m for x in ("tree", "forest")) else a
        z = np.concatenate([np.ravel(f(X[sl], t[sl], y[sl], p, **DEFAULT[m])) for p in [X[b]]]); K[m] = cells(z)
        print(yn, m, round(time.time() - z0), "s", "qini", round(qini(bcurve(*K[m], v, u)) * 100, 4), flush=True)
    g0 = {m: bcurve(*K[m], v, u) for m in K}; bs = {m: np.zeros((B, 101)) for m in K}; rng = np.random.default_rng(1)
    for k in range(B):
        wt = rng.poisson(1, len(u)).astype(float)
        for m in K: bs[m][k] = bcurve(*K[m], v, u, wt)
    qb = {m: np.array([qini(x) for x in bs[m]]) * 100 for m in K}
    for m in K:
        summ.append(dict(outcome=yn, model=m, qini=qini(g0[m]) * 100, qini_lo=np.quantile(qb[m], .025), qini_hi=np.quantile(qb[m], .975),
                         auuc=area(g0[m]) * 100, **{f"gain{q}": g0[m][q] * 100 for q in (10, 20, 30, 50, 100)}))
        lo, hi = np.quantile(bs[m], [.025, .975], axis=0)
        cur += [dict(outcome=yn, model=m, q=q, gain=x * 100, lo=l * 100, hi=h * 100, random=q * g0[m][-1] * 100) for q, x, l, h in zip(GRID, g0[m], lo, hi)]
    ms = [m for m in K if not m.startswith("Resp")]; D = np.array([qb[m] - qb["Response logit"] for m in ms]); D2 = np.array([qb[m] - qb["Response LightGBM"] for m in ms])
    se = D.std(1, ddof=1); c = np.quantile(np.abs((D - D.mean(1, keepdims=True)) / se[:, None]).max(0), .95)
    for j, m in enumerate(ms):
        e = (qini(g0[m]) - qini(g0["Response logit"])) * 100; e2 = (qini(g0[m]) - qini(g0["Response LightGBM"])) * 100
        pair.append(dict(outcome=yn, model=m, diff=e, sim_lo=e - c * se[j], sim_hi=e + c * se[j], vs_lgb=e2, lgb_lo=np.quantile(D2[j], .025), lgb_hi=np.quantile(D2[j], .975)))
    for n_, t_ in dict(criteo_qini=summ, criteo_vs_response=pair, criteo_curves=cur, criteo_ate=ate).items(): pd.DataFrame(t_).to_csv(TAB / f"{n_}.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 50)
for t_ in (ate, summ, pair): print(pd.DataFrame(t_).round(4).to_string())
