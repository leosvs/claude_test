import json, time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from common import *; from uplift_models import *
d = contrast(load_train(), "any").reset_index(drop=True); X = design(d).to_numpy(); w = d.t.to_numpy().astype(int)
best, log, oof = {}, [], {}
for yn in ("visit", "conversion"):
    y = d[yn].to_numpy().astype(int); st = d.segment.astype(str) + y.astype(str)
    folds = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, st)) for s in (500, 501)]
    for m, (f, grid) in MODELS.items():
        cand = []
        for k in grid:
            ss = []
            for fo in folds:
                s = np.zeros(len(y))
                for a, b in fo: s[b] = f(X[a], w[a], y[a], X[b], **k)
                ss.append(s)
            q = np.mean([qini(curve(s, y, w)) for s in ss]) * 100
            crit = -np.mean([log_loss(y, s) for s in ss]) if m.startswith("Response") else q
            cand.append((crit, k, np.mean(ss, 0))); log.append(dict(outcome=yn, model=m, params=str(k), qini=q, criterion=crit))
        b = max(cand, key=lambda c: c[0]); best[f"{yn}|{m}"] = b[1]; oof[f"{yn}|{m}"] = b[2]
        print(yn, m, b[1], round(b[0], 4), time.strftime("%X"), flush=True)
pd.DataFrame(log).to_csv(TAB / "tuning_log.csv", index=False)
json.dump(best, open(ROOT / "results/tuned_params.json", "w"), indent=1)
pd.DataFrame(oof).assign(row_id=d.row_id).to_parquet(ROOT / "data/processed/oof_tuned.parquet")
