import sys, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BL, OR, GR = "#2a5c8a", "#d9822b", "#8a8a8a"
for L in ("pt", "en"):
    T = lambda p, e: p if L == "pt" else e
    OUT = {"visit": T("Visita", "Visit"), "conversion": T("Conversão", "Conversion"), "spend": T("Gasto (US$)", "Spend (US$)")}
    def save(f, n): f.tight_layout(); f.savefig(ROOT / f"results/figures/{n}_{L}.png", dpi=170, bbox_inches="tight"); plt.close(f)
    d = load_train(); te = pd.read_parquet(ROOT / "data/processed/test.parquet", columns=["segment"])
    AR = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]; AL = T(["Nenhum", "Masculino", "Feminino"], ["None", "Men's", "Women's"])
    f, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    a, b = (x.segment.value_counts()[AR].to_numpy() for x in (d, te))
    ax[0].bar(AL, a, color=BL, label=T("Treino", "Train")); ax[0].bar(AL, b, bottom=a, color=OR, label=T("Teste", "Test"))
    ax[0].set_ylim(0, 28000); ax[0].legend(ncol=2, frameon=False); ax[0].set_title(T("Clientes por braço", "Customers per arm"))
    for x, y in zip(ax[1:], ["visit", "conversion"]):
        g = d.groupby("segment")[y]; m, se = g.mean()[AR] * 100, (g.std() / np.sqrt(g.size()))[AR] * 100
        x.bar(AL, m, yerr=1.96 * se, color=[GR, BL, OR], capsize=4); x.set_title(OUT[y] + T(" por braço, treino (%, IC 95%)", " by arm, train (%, 95% CI)"))
    save(f, "step1_data")
    s = pd.read_csv(TAB / "step2_smd.csv", index_col=0)[::-1]; nl = pd.read_csv(TAB / "step2_null_auc.csv"); pt = pd.read_csv(TAB / "step2_predict_treatment.csv").set_index("model")
    f, ax = plt.subplots(figsize=(8, 6))
    for c, k, l, mk in zip(s.columns, [GR, BL, OR], T(["Qualquer email", "Masculino", "Feminino"], ["Any email", "Men's", "Women's"]), "osD"):
        ax.scatter(s[c], range(len(s)), color=k, label=l, marker=mk, s=28)
    for v in (-.1, .1): ax.axvline(v, ls="--", color="k", lw=.8)
    ax.axvline(0, color="k", lw=.6); ax.set_yticks(range(len(s)), [i.replace("$", r"\$") for i in s.index]); ax.set_xlabel(T("Diferença padronizada (SMD) vs. nenhum email; tracejado = ±0,1", "Standardized mean difference vs. no email; dashed = ±0.1"))
    ax.legend(frameon=False, loc="lower right"); save(f, "step2_love")
    f, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for x, m in zip(ax, ["logit", "lightgbm"]):
        x.hist(nl[m], bins=25, color="#c9d6e3"); x.axvline(pt.auc[m], color=OR, lw=2, label=f"AUC = {pt.auc[m]:.4f}, p = {pt.p_perm[m]:.2f}")
        x.set(title=m, xlabel=T("AUC sob tratamento permutado (200x)", "AUC under permuted treatment (200x)")); x.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.2))
    save(f, "step2_permutation")
    r = pd.read_csv(TAB / "step3_ate.csv"); f, ax = plt.subplots(1, 3, figsize=(13, 3))
    for x, y in zip(ax, OUTCOMES):
        k = 100 if y != "spend" else 1; q = r[r.outcome == y]
        for j, (c, off, col, lab) in enumerate([("effect", .1, BL, T("Diferença de médias", "Difference in means")), ("adj", -.1, OR, T("Regressão ajustada", "Adjusted regression"))]):
            lo, hi = (q.lo, q.hi) if c == "effect" else (q.adj_lo, q.adj_hi)
            x.errorbar(q[c] * k, np.arange(3)[::-1] + off, xerr=[(q[c] - lo) * k, (hi - q[c]) * k], fmt="o", color=col, capsize=3, label=lab)
        x.axvline(0, color="k", lw=.8); x.set_ylim(-.5, 2.5); x.set_title(OUT[y] + ("" if y == "spend" else " (p.p.)"))
        x.set_yticks([2, 1, 0], T(["Qualquer", "Masculino", "Feminino"], ["Any", "Men's", "Women's"]))
    f.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.1)); save(f, "step3_ate")
    sub = pd.read_csv(TAB / "step4_subgroups.csv"); tr = dict(recencia="recency", gasto="past spend", novo="newbie", categoria="category", canal="channel", regiao="region", antigo="existing", masculina="men's", feminina="women's", ambas="both")
    lv = {"novo": "new", "T1 baixo": "T1 low", "T3 alto": "T3 high", "Surburban": "Suburban"}
    f, ax = plt.subplots(1, 2, figsize=(12, 7), sharey=True)
    for x, y in zip(ax, ["conversion", "visit"]):
        q = sub[(sub.contrast == "any") & (sub.outcome == y)][::-1]; e = r[(r.contrast == "any") & (r.outcome == y)].effect.iloc[0] * 100
        x.errorbar(q.effect * 100, range(len(q)), xerr=196 * q.se, fmt="o", color=BL, capsize=2); x.axvline(0, color="k", lw=.8); x.axvline(e, ls="--", color=GR, label=f"ATE = {e:.2f}")
        x.set(title=OUT[y], xlabel=T("Efeito (p.p., IC 95% sem correção)", "Effect (p.p., uncorrected 95% CI)")); x.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.08))
        x.set_yticks(range(len(q)), [f"{a}: {b}" if L == "pt" else f"{tr[a]}: {lv.get(b, tr.get(b, b))}" for a, b in zip(q.attribute, q.level)])
    save(f, "step4_forest")
    c = pd.read_csv(TAB / "step7_curves.csv"); z = pd.read_csv(TAB / "step7_qini_auuc.csv")
    for y in ("visit", "conversion"):
        ms = list(z.model.unique()); f, ax = plt.subplots(3, 3, figsize=(12, 10), sharex=True, sharey=True)
        for x, m in zip(ax.flat, ms):
            q = c[(c.outcome == y) & (c.model == m)]; v = z[(z.outcome == y) & (z.model == m)].iloc[0]; col = OR if m.startswith("Resp") else BL
            x.fill_between(q.q * 100, q.lo, q.hi, color=col, alpha=.18); x.plot(q.q * 100, q.gain, color=col); x.plot(q.q * 100, q.random, "--", color="k", lw=.9)
            x.set_title(f"{m}\nQini {v.qini:.3f} [{v.qini_lo:.3f}; {v.qini_hi:.3f}]", fontsize=9.5)
        f.supxlabel(T("Clientes contatados (%)", "Customers contacted (%)")); f.supylabel(OUT[y] + T(": ganho incremental (p.p. da base)", ": incremental gain (p.p. of base)"))
        save(f, f"step7_qini_{y}")
    f, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for x, y in zip(ax, ["visit", "conversion"]):
        q = z[z.outcome == y][::-1]
        for i, (_, v) in enumerate(q.iterrows()):
            x.errorbar(v.qini, i, xerr=[[v.qini - v.qini_lo], [v.qini_hi - v.qini]], fmt="o", capsize=3, color=OR if v.model.startswith("Resp") else BL)
        x.axvline(0, ls="--", color="k", lw=.9); x.set_yticks(range(len(q)), q.model); x.set(title=OUT[y], xlabel=T("Qini (p.p., IC 95%)", "Qini (p.p., 95% CI)"))
    save(f, "step7_qini_compare")
