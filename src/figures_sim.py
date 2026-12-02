from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
m = pd.read_csv(TAB / "simulation_map.csv"); m = m[m.cv > 0]; m["ev"] = (m.n * m.rate / 3).round().astype(int); l = m[m.family == "logit"]
C = {-.5: "#2a5c8a", 0.: "#4a9a6a", .5: "#d9822b", .9: "#b03a2e"}
for L in ("pt", "en"):
    t = lambda a, b: a if L == "pt" else b
    f, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    for r, c in C.items():
        g = l[l.rho == r]; a = g.groupby("cv").qini.mean(); ax[0, 0].plot(a.index, a, "o-", color=c, label=f"ρ = {r:g}")
        a = g.groupby("ev").qini.mean(); ax[0, 1].plot(a.index, a, "o-", color=c)
        ax[1, 0].plot([10, 20, 30, 50], g[["g10", "g20", "g30", "g50"]].mean(), "o-", color=c)
        ax[1, 1].plot([.5, 1, 1.5], g[["profit0.5", "profit1", "profit1.5"]].mean(), "o-", color=c)
    ax[0, 1].set_xscale("log")
    for x, T, X, Y in zip(ax.flat, t(["Variação do efeito", "Eventos no controle do treino", "Orçamento", "Custo"], ["Effect variation", "Events in training control", "Budget", "Cost"]),
        t(["cv do efeito", "Eventos esperados (log)", "Clientes contatados (%)", "Custo / (valor × efeito médio)"], ["cv of the effect", "Expected events (log)", "Customers contacted (%)", "Cost / (value × average effect)"]),
        t(["Qini/ATE", "Qini/ATE", "Ganho / ATE", "Lucro / (valor × ATE)"], ["Qini/ATE", "Qini/ATE", "Gain / ATE", "Profit / (value × ATE)"])):
        x.axhline(0, color="k", lw=.8); x.set(title=T, xlabel=X, ylabel=t("Uplift − resposta: ", "Uplift − response: ") + Y)
    ax[0, 0].legend(frameon=False); f.tight_layout(); f.savefig(ROOT / f"results/figures/sim_conditions_{L}.png", dpi=170, bbox_inches="tight"); plt.close(f)
