from common import *
from scipy.stats import t as T_
d = pd.read_parquet(ROOT / "results/simulation.parquet"); K = ["form", "cv", "rho", "rate", "n"]
mets = ["qini", "g10", "g20", "g30", "g50", "profit0.5", "profit1", "profit1.5"]
p = d.pivot_table(index=K + ["rep"], columns="model", values=mets); rows = []
for fam in ("logit", "lgbm"):
    for k, g in p.groupby(level=K):
        r = dict(zip(K, k), family=fam)
        for m in mets:
            x = (g[(m, "S " + fam)] - g[(m, "R " + fam)]).dropna(); r["reps"] = len(x)
            if len(x) < 3: continue
            h = T_.ppf(.975, len(x) - 1) * x.std() / np.sqrt(len(x)); r[m] = x.mean(); r[m + "_lo"], r[m + "_hi"] = x.mean() - h, x.mean() + h
        if "qini" in r: r["verdict"] = "uplift" if r["qini_lo"] > 0 and r["qini"] >= .01 else "resposta" if r["qini_hi"] < 0 and r["qini"] <= -.01 else "empate"
        r["oracle"] = g[("qini", "oracle")].mean(); rows.append(r)
R = pd.DataFrame(rows); R.to_csv(TAB / "simulation_map.csv", index=False); pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)
print("celulas", len(R), "| reps min", R.reps.min(), "| cv=0:", R[R.cv == 0].verdict.value_counts().to_dict())
R = R[R.cv > 0]; print("\nGERAL (cv>0)\n", R.groupby("family").verdict.value_counts().unstack())
for c in ("form", "cv", "rho", "rate", "n"): print("\n", R.groupby(["family", c]).verdict.value_counts().unstack(fill_value=0))
print("\nMEDIA dif Qini/ATE por rho x n\n", R.groupby(["family", "rho", "n"]).qini.mean().unstack().round(3))
print("\nMEDIA por rho x taxa\n", R.groupby(["family", "rho", "rate"]).qini.mean().unstack().round(3)); print("\nMEDIA por cv x rho\n", R.groupby(["family", "cv", "rho"]).qini.mean().unstack().round(3))
R["eventos_controle"] = R.n * R.rate / 3; b = pd.cut(R.eventos_controle, [0, 50, 200, 1000, 5000, 1e9]); print("\nEVENTOS CONTROLE x rho\n", R.groupby(["family", b, "rho"], observed=True).qini.mean().unstack().round(3))
print("\nFRACAO / LUCRO dif media por rho\n", R.groupby(["family", "rho"])[["g10", "g20", "g30", "g50", "profit0.5", "profit1", "profit1.5"]].mean().round(3))
print("\nPONTO HILLSTROM (n=45k, taxa 15% visita e 0,5% conversao)\n", R[(R.n == 45000) & R.rate.isin([.005, .15]) & (R.family == "logit")][K + ["qini", "qini_lo", "qini_hi", "verdict"]].round(3).to_string())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
for L in ("pt", "en"):
    t = lambda a, e: a if L == "pt" else e
    f, ax = plt.subplots(2, 4, figsize=(14, 7.5)); lim = .2
    for i, fam in enumerate(("logit", "lgbm")):
        for j, rho in enumerate((-.5, 0, .5, .9)):
            M = R[(R.family == fam) & (R.rho == rho)].groupby(["rate", "n"]).qini.mean().unstack(); x = ax[i, j]
            im = x.imshow(M, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
            for a in range(M.shape[0]):
                for b_ in range(M.shape[1]): x.text(b_, a, f"{M.iloc[a, b_]:+.2f}", ha="center", va="center", color="white" if abs(M.iloc[a, b_]) > .13 else "black")
            x.set_xticks(range(4), ["5k", "20k", "45k", "200k"]); x.set_yticks(range(3), ["0.5%", "5%", "15%"]); x.set_title(f"{fam}, ρ = {rho}")
    f.supxlabel(t("Tamanho do treino", "Training size")); f.supylabel(t("Taxa base", "Base rate"))
    f.tight_layout(); f.colorbar(im, ax=ax, shrink=.7, label=t("Qini/ATE: uplift − resposta (azul = uplift)", "Qini/ATE: uplift − response (blue = uplift)")); f.savefig(ROOT / f"results/figures/sim_map_{L}.png", dpi=170, bbox_inches="tight"); plt.close(f)
