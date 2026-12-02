from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
BL, OR = "#2a5c8a", "#d9822b"; z = pd.read_csv(TAB / "final_qini.csv"); r = pd.read_csv(TAB / "posttest_resplit.csv")
c = pd.read_csv(TAB / "criteo_ipw.csv"); lc = pd.read_csv(TAB / "final_curves.csv")
for L in ("pt", "en"):
    T = lambda p, e: p if L == "pt" else e
    O = {"visit": T("Visita", "Visit"), "conversion": T("Conversão", "Conversion")}
    def save(f, n): f.tight_layout(); f.savefig(ROOT / f"results/figures/{n}_{L}.png", dpi=170, bbox_inches="tight"); plt.close(f)
    f, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    for x, y in zip(ax, O):
        for m, col in (("S-learner logit", BL), ("Causal forest", "#4a9a6a"), ("Response logit", OR), ("Uplift random forest (KL)", "#8a5fa8")):
            q = lc[(lc.outcome == y) & (lc.model == m)]; x.plot(q.q * 100, q.gain, color=col, label=m)
        x.plot(q.q * 100, q.random, "k--", lw=.9, label=T("Aleatório", "Random")); x.set(title=O[y], xlabel=T("Clientes contatados (%)", "Customers contacted (%)"), ylabel=T("Ganho incremental (p.p.)", "Incremental gain (p.p.)"))
    ax[0].legend(frameon=False, fontsize=9); save(f, "final_curves")
    f, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for x, y in zip(ax, O):
        ms = ["S-learner logit", "T-learner logit", "S-learner LightGBM", "Response logit", "Response LightGBM"]
        x.boxplot([r[(r.outcome == y) & (r.model == m)].qini for m in ms], vert=False, tick_labels=ms, whis=(0, 100))
        x.scatter([z[(z.outcome == y) & (z.model == m)].qini.iloc[0] for m in ms], range(1, 6), color=OR, zorder=3, label=T("Teste oficial", "Official test")); x.axvline(0, ls="--", color="k", lw=.8)
        x.set(title=O[y], xlabel=T("Qini (p.p.), 40 re-sorteios", "Qini (p.p.), 40 re-splits")); x.invert_yaxis()
    ax[0].legend(frameon=False); save(f, "resplit")
    f, ax = plt.subplots(1, 2, figsize=(12, 3.8))
    for x, y in zip(ax, O):
        q = c[c.outcome == y][::-1].reset_index(drop=True)
        x.errorbar(q.qini_ipw, q.index, xerr=[q.qini_ipw - q.lo, q.hi - q.qini_ipw], fmt="o", color=BL, capsize=3, label=T("IPW (IC 95%)", "IPW (95% CI)"))
        x.scatter(q.qini_raw, q.index, marker="x", color=OR, label=T("Bruto", "Raw"), zorder=3); x.set_yticks(q.index, q.model); x.set(title="Criteo: " + O[y], xlabel="Qini (p.p.)")
    ax[1].legend(frameon=False); save(f, "criteo_ipw")
