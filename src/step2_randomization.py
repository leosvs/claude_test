"""Etapa 2: balanceamento. Usa só covariáveis pré-tratamento, nunca outcomes."""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2, chisquare
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from lightgbm import LGBMClassifier

ROOT = Path(__file__).resolve().parents[1]
SEED, N_PERM = 42, 200
COV = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "history_segment"]
cols = COV + ["segment", "treatment"]
df = pd.concat([pd.read_parquet(ROOT / f"data/processed/{s}.parquet", columns=cols)
                for s in ("train", "test")], ignore_index=True)
df["log_history"] = np.log(df.history)
X = pd.get_dummies(df[COV + ["log_history"]], dtype=float)

print("SRM (1/3 por braço): p =", round(chisquare(df.segment.value_counts()).pvalue, 4))

def smd(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
c = X[df.treatment == 0]
tab = pd.DataFrame({"any_vs_none": smd(X[df.treatment == 1], c),
                    "mens_vs_none": smd(X[df.segment == "Mens E-Mail"], c),
                    "womens_vs_none": smd(X[df.segment == "Womens E-Mail"], c)})
tab.to_csv(ROOT / "results/tables/step2_smd.csv")
print(tab.round(4)); print("max |SMD|:", tab.abs().max().round(4).to_dict())

# Teste conjunto (LR), sem categorias de referência nem colunas colineares
Z = pd.get_dummies(df[["recency", "log_history", "mens", "womens", "newbie", "zip_code", "channel"]],
                   drop_first=True, dtype=float)
Z = sm.add_constant((Z - Z.mean()) / Z.std())
print("\nLR conjunto any vs none: p =", round(sm.Logit(df.treatment, Z).fit(disp=0).llr_pvalue, 4))
m = sm.MNLogit(df.segment.astype("category").cat.codes, Z).fit(disp=0)
print("LR conjunto 3 braços:    p =", round(m.llr_pvalue, 4))

# Prever o tratamento fora da amostra; referência = prever a proporção
t = df.treatment.to_numpy()
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
models = {"logit": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
          "lightgbm": LGBMClassifier(n_estimators=100, num_leaves=15, min_child_samples=200,
                                     learning_rate=0.05, random_state=SEED, verbose=-1, n_jobs=-1)}
Xn = X.to_numpy()
def auc(mod, y):
    p = cross_val_predict(mod, Xn, y, cv=cv, method="predict_proba")[:, 1]
    return roc_auc_score(y, p), log_loss(y, p)
base = log_loss(t, np.full(len(t), t.mean()))
rng = np.random.default_rng(SEED); rows = []; nulls = {}
for name, mod in models.items():
    a, ll = auc(mod, t)
    null = nulls[name] = np.array([auc(mod, rng.permutation(t))[0] for _ in range(N_PERM)])
    rows.append(dict(model=name, auc=a, logloss=ll, logloss_baseline=base,
                     null_lo=np.quantile(null, .025), null_hi=np.quantile(null, .975),
                     p_perm=(1 + (null >= a).sum()) / (N_PERM + 1)))
res = pd.DataFrame(rows); res.to_csv(ROOT / "results/tables/step2_predict_treatment.csv", index=False)
print("\n", res.round(5).to_string())
pd.DataFrame(nulls).to_csv(ROOT / "results/tables/step2_null_auc.csv", index=False)
