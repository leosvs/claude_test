"""Etapa 4: subgrupos e interações, conforme PLANO_ANALISE.md. Só treino."""
import numpy as np, pandas as pd, statsmodels.api as sm
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import *
d0 = load_train()
d0["recencia"] = pd.cut(d0.recency, [0, 4, 8, 12], labels=["1-4", "5-8", "9-12"]).astype(str)
q = d0.history.quantile([1/3, 2/3]).to_numpy(); print("cortes dos tercis de gasto:", q.round(2))
d0["gasto"] = pd.cut(d0.history, [-np.inf, *q, np.inf], labels=["T1 baixo", "T2", "T3 alto"]).astype(str)
d0["novo"] = d0.newbie.map({0: "antigo", 1: "novo"})
d0["categoria"] = np.select([(d0.mens == 1) & (d0.womens == 1), d0.mens == 1, d0.womens == 1],
                            ["ambas", "masculina", "feminina"], "nenhuma")
d0["canal"], d0["regiao"] = d0.channel, d0.zip_code
A = ["recencia", "gasto", "novo", "categoria", "canal", "regiao"]
for a in A: print(d0[a].value_counts().to_dict())
def dm(d, attrs):
    return pd.concat([pd.get_dummies(d[a], prefix=a, drop_first=True, dtype=float) for a in attrs], axis=1)
def wald(d, y, attrs, logit=False):
    G = dm(d, attrs); I = G.mul(d.t, axis=0).add_suffix(":t")
    X = pd.concat([d[["t"]], G, I], axis=1); X.insert(0, "const", 1.0)
    m = sm.Logit(d[y], X).fit(disp=0, maxiter=100) if logit else sm.OLS(d[y], X).fit(cov_type="HC3")
    if logit: assert m.mle_retvals["converged"]
    R = np.zeros((I.shape[1], X.shape[1])); R[:, -I.shape[1]:] = np.eye(I.shape[1])
    w = m.wald_test(R, use_f=False, scalar=True); return float(w.statistic), I.shape[1], float(w.pvalue)
sub, tests, glob = [], [], []
for c in CONTRASTS:
    d = contrast(d0, c)
    for y in OUTCOMES:
        for a in A:
            for lv, g in d.groupby(a):
                r = diff(g, y); r["events_c"] = int((g.loc[g.t == 0, y] > 0).sum())
                r["p"] = 2 * norm.sf(abs(r["effect"] / r["se"]))
                sub.append(dict(contrast=c, outcome=y, attribute=a, level=lv, **r))
            for scale in ["linear"] + (["logit"] if y != "spend" else []):
                s, df_, p = wald(d, y, [a], scale == "logit")
                primary = c == "any" and y != "spend" and scale == "linear"
                tests.append(dict(block="PRIMARIO" if primary else f"{c}|{scale}|" + ("spend" if y == "spend" else "conv+visit"),
                                  contrast=c, outcome=y, scale=scale, attribute=a, chi2=s, df=df_, p=p))
        s, df_, p = wald(d, y, A); glob.append(dict(contrast=c, outcome=y, chi2=s, df=df_, p=p))
sub, tests, glob = map(pd.DataFrame, (sub, tests, glob))
for m, k in (("holm", "p_holm"), ("fdr_bh", "p_bh")):
    tests[k] = tests.groupby("block").p.transform(lambda p: multipletests(p, method=m)[1])
sub["p_holm"] = sub.groupby(["contrast", "outcome"]).p.transform(lambda p: multipletests(p, method="holm")[1])
for n, t in (("subgroups", sub), ("interactions", tests), ("global", glob)):
    t.to_csv(TAB / f"step4_{n}.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 50)
print("\nPRIMARIO\n", tests[tests.block == "PRIMARIO"].round(4).to_string())
print("\nGLOBAL\n", glob.round(4).to_string())
print("\nEXPLORATORIO com p<0.05 sem correcao\n", tests[(tests.block != "PRIMARIO") & (tests.p < .05)].round(4).to_string())
print("\nSUBGRUPOS (any)\n", sub[(sub.contrast == "any") & (sub.outcome != "spend")].round(4).to_string())
cw = sub[(sub.attribute == "categoria") & (sub.contrast != "any") & (sub.outcome != "spend")]
print("\nCATEGORIA x EMAIL\n", cw[["contrast", "outcome", "level", "effect", "lo", "hi"]].round(4).to_string())
fig, axs = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
for ax, y, tt in zip(axs, ["conversion", "visit"], ["Conversão", "Visita"]):
    s = sub[(sub.contrast == "any") & (sub.outcome == y)].iloc[::-1]
    yy = np.arange(len(s))
    ax.errorbar(s.effect * 100, yy, xerr=1.96 * s.se * 100, fmt="o", color="#2a5c8a", capsize=2)
    ate = diff(contrast(d0, "any"), y)["effect"] * 100
    ax.axvline(ate, ls="--", color="#888", label=f"ATE = {ate:.2f} p.p."); ax.axvline(0, color="k", lw=.8)
    ax.set(title=tt, xlabel="Efeito do email (p.p., IC 95% sem correção)"); ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08))
    ax.set_yticks(yy, s.attribute + ": " + s.level)
fig.tight_layout(); fig.savefig(ROOT / "results/figures/step4_forest.png", dpi=200)
