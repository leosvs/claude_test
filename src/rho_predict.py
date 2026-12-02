import json; from sklearn.model_selection import train_test_split
from common import *; from uplift_models import *
P = json.loads((ROOT / "results/tuned_params.json").read_text())
te = pd.read_parquet(ROOT / "data/processed/test.parquet"); te["log_history"] = np.log(te.history); D = pd.concat([load_train(), te], ignore_index=True); rows = []
for c in CONTRASTS:
    d = contrast(D, c).reset_index(drop=True); X = design(d).to_numpy(); w = d.t.to_numpy().astype(int); y = d.visit.to_numpy()
    for r in range(40):
        a, b = train_test_split(np.arange(len(d)), test_size=.3, random_state=3000 + r, stratify=d.segment); ate = y[b][w[b] == 1].mean() - y[b][w[b] == 0].mean(); s = {}
        for m in ("S-learner logit", "Response logit"): s[m] = MODELS[m][0](X[a], w[a], y[a], X[b], **P["visit|" + m])
        q = {m: qini(curve(v, y[b], w[b])) * 100 for m, v in s.items()}
        rows.append(dict(contrast=c, rep=r, S=q["S-learner logit"], R=q["Response logit"], diff=q["S-learner logit"] - q["Response logit"], diff_ate=(q["S-learner logit"] - q["Response logit"]) / ate / 100, spear=pd.Series(s["S-learner logit"]).corr(pd.Series(s["Response logit"]), method="spearman")))
R = pd.DataFrame(rows); R.to_csv(TAB / "rho_prediction.csv", index=False)
print(R.groupby("contrast")[["S", "R", "diff", "diff_ate", "spear"]].mean().round(3)); print("positivos de 40:", R.groupby("contrast")["diff"].apply(lambda x: (x > 0).sum()).to_dict()); p = R.pivot(index="rep", columns="contrast", values="diff_ate"); z = p.womens - p.mens; print("fem - masc:", z.mean().round(3), "positivo em", (z > 0).sum())
h = pd.read_csv(TAB / "rho_hillstrom.csv"); k = pd.read_csv(TAB / "rho_criteo.csv")
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
for L in ("pt", "en"):
    T = lambda a, b: a if L == "pt" else b; x = []
    for c, n in zip(("womens", "any", "mens"), T(("Hillstrom visita: email feminino", "Hillstrom visita: qualquer email", "Hillstrom visita: email masculino"), ("Hillstrom visit: women's email", "Hillstrom visit: any email", "Hillstrom visit: men's email"))):
        q = h[(h.data == "Hillstrom 64k") & (h.contrast == c) & (h.base == "A") & (h.outcome == "visit")].iloc[0]; x.append((n, q.rho, q.rho_lo, q.rho_hi))
    for y, n in (("visit", T("Criteo visita", "Criteo visit")), ("conversion", T("Criteo conversão", "Criteo conversion"))):
        for j, q in k[(k.weight == "IPW") & (k.outcome == y)].iterrows(): x.append((f"{n} ({T('metade', 'half')} {q.half + 1})", q.rho, q.rho_lo, q.rho_hi))
    f, ax = plt.subplots(figsize=(9, 4)); x = x[::-1]
    for i, (n, r, lo, hi) in enumerate(x): ax.errorbar(r, i, xerr=[[r - lo], [hi - r]], fmt="o", color="#d9822b" if "Criteo" in n else "#2a5c8a", capsize=3)
    ax.set_yticks(range(len(x)), [n[0] for n in x]); ax.axvline(0, color="k", lw=.8); ax.axvline(1, color="k", lw=.8, ls="--"); ax.set_xlabel(T("ρ estimado (IC 95%)", "Estimated ρ (95% CI)")); f.tight_layout(); f.savefig(ROOT / f"results/figures/rho_{L}.png", dpi=170); plt.close(f)
