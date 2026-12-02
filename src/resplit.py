"""Diagnóstico pós-teste: distribuição do Qini e do ATE em 40 re-sorteios 70/30."""
import json
from sklearn.model_selection import train_test_split
from common import *; from uplift_models import *
P = json.loads((ROOT / "results/tuned_params.json").read_text())
te = pd.read_parquet(ROOT / "data/processed/test.parquet"); te["log_history"] = np.log(te.history)
d = contrast(pd.concat([load_train(), te], ignore_index=True), "any"); X = design(d).to_numpy(); w = d.t.to_numpy().astype(int)
rows = []
for r in range(40):
    a, b = train_test_split(np.arange(len(d)), test_size=.3, random_state=3000 + r, stratify=d.segment)
    for yn in ("visit", "conversion"):
        y = d[yn].to_numpy().astype(int); ate = (y[b][w[b] == 1].mean() - y[b][w[b] == 0].mean()) * 100
        for m in ("S-learner logit", "T-learner logit", "S-learner LightGBM", "Response logit", "Response LightGBM"):
            s = MODELS[m][0](X[a], w[a], y[a], X[b], **P[f"{yn}|{m}"])
            rows.append(dict(rep=r, outcome=yn, model=m, qini=qini(curve(s, y[b], w[b])) * 100, ate=ate))
R = pd.DataFrame(rows); R.to_csv(TAB / "posttest_resplit.csv", index=False)
print(R.groupby(["outcome", "model"])[["qini", "ate"]].describe(percentiles=[.05, .95]).round(3).to_string())
pv = R.pivot_table(index=["outcome", "rep"], columns="model", values="qini")
for m in pv: print(m, pv[m].sub(pv["Response logit"]).groupby("outcome").agg(["mean", lambda s: (s > 0).mean()]).round(3).to_dict())
