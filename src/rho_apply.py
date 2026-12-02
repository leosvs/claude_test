from common import *; from uplift_models import design; from rho import estimate
import gc
te = pd.read_parquet(ROOT / "data/processed/test.parquet"); te["log_history"] = np.log(te.history); tr = load_train(); rows = []
for smp, D in (("64k", pd.concat([tr, te], ignore_index=True)), ("treino", tr)):
    for c in CONTRASTS:
        d = contrast(D, c); X = design(d).to_numpy(); X = (X - X.mean(0)) / X.std(0)
        iu = np.triu_indices(X.shape[1], 1); XB = np.hstack([X, X[:, iu[0]] * X[:, iu[1]]]); XB = XB[:, XB.std(0) > 1e-9]
        for b, Z in (("A", X), ("B", XB)):
            for y in ("visit", "conversion"): rows.append(dict(data="Hillstrom " + smp, contrast=c, base=b, outcome=y, n=len(d), **estimate(Z, d.t.to_numpy().astype(int), d[y].to_numpy().astype(float))))
R = pd.DataFrame(rows); R.to_csv(TAB / "rho_hillstrom.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 50); k = ["data", "contrast", "base", "outcome", "ident", "rho", "rho_lo", "rho_hi", "cv", "cv_lo", "cv_hi", "ate", "zVt", "zV0", "zC"]
print(R.reindex(columns=k).round(3).to_string())
from lightgbm import LGBMClassifier
F = [f"f{i}" for i in range(12)]
d = pd.read_csv(ROOT / "data/raw/criteo.csv.gz", usecols=F + ["treatment", "conversion", "visit"], dtype={**{f: "float32" for f in F}, "treatment": "int8", "conversion": "int8", "visit": "int8"})
i = np.random.default_rng(42).permutation(len(d))[:5_000_000]; s = d.iloc[i].reset_index(drop=True); del d; gc.collect()
X = s[F].to_numpy(); t = s.treatment.to_numpy().astype(int); a, b = slice(0, 2_000_000), slice(2_000_000, None)
e = LGBMClassifier(n_estimators=200, num_leaves=31, learning_rate=.05, min_child_samples=1000, random_state=1, verbose=-1).fit(X[a], t[a])
p = np.clip(e.predict_proba(X[b])[:, 1], .01, .99); v = t[b]; wi = np.where(v == 1, v.mean() / p, (1 - v.mean()) / (1 - p)); Xb = X[b]; cols = []
for j in range(12):
    q = np.unique(np.quantile(Xb[:, j], np.linspace(0, 1, 11))[1:-1]); k_ = np.searchsorted(q, Xb[:, j], "right"); u = np.unique(k_)
    cols += [(k_ == h).astype("float32") for h in u[1:]]
Z = np.column_stack(cols); del cols, X, Xb; gc.collect(); print("Criteo base:", Z.shape, flush=True); out = []
for y in ("visit", "conversion"):
    u = s[y].to_numpy()[b].astype(float)
    for nm, wt in (("IPW", wi), ("bruto", None)):
        # duas metades de 1,5 milhão (memória): cada metade dá uma estimativa independente
        for h in (0, 1):
            sl = slice(h * 1_500_000, (h + 1) * 1_500_000); out.append(dict(data="Criteo", weight=nm, half=h, outcome=y, **estimate(Z[sl], v[sl], u[sl], None if wt is None else wt[sl]))); print(out[-1], flush=True)
pd.DataFrame(out).to_csv(TAB / "rho_criteo.csv", index=False); print(pd.DataFrame(out).reindex(columns=["weight", "half", "outcome", "ident", "rho", "rho_lo", "rho_hi", "cv", "cv_lo", "cv_hi", "ate", "zVt", "zV0", "zC"]).round(3).to_string())
