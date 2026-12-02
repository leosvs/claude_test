"""Abre o teste UMA vez. Parâmetros congelados em results/tuned_params.json."""
import json, sys, hashlib, datetime
from common import *; from uplift_models import *
lock = ROOT / "results/TESTE_ABERTO.json"
if lock.exists(): sys.exit("Teste já aberto: " + lock.read_text())
pf = ROOT / "results/tuned_params.json"; P = json.loads(pf.read_text()); B = 1000
lock.write_text(json.dumps(dict(quando=str(datetime.datetime.now()), sha_params=hashlib.sha256(pf.read_bytes()).hexdigest())))
tr = contrast(load_train(), "any").reset_index(drop=True)
te = pd.read_parquet(ROOT / "data/processed/test.parquet"); te["log_history"] = np.log(te.history)
te = contrast(te, "any").reset_index(drop=True)
X, Z = design(tr), design(te); assert list(X) == list(Z); X, Z = X.to_numpy(), Z.to_numpy()
w, v = tr.t.to_numpy().astype(int), te.t.to_numpy().astype(int); n = len(te)
gs = pd.read_csv(ROOT / "data/processed/grf_scores_test.csv").set_index("row_id").loc[te.row_id]
oof = pd.read_parquet(ROOT / "data/processed/oof_tuned.parquet"); assert (oof.row_id.to_numpy() == tr.row_id.to_numpy()).all()
ate = [dict(outcome=o, **diff(te, o)) for o in OUTCOMES]; pd.DataFrame(ate).to_csv(TAB / "final_ate_test.csv", index=False)
print("ATE no teste\n", pd.DataFrame(ate).round(5).to_string())
idx = [np.random.default_rng(7 + k).integers(0, n, n) for k in range(B)]
summ, pair, cur, prof, learn = [], [], [], [], []; scores = {}
V, C0 = 36., .10
for yn in ("visit", "conversion"):
    y, u = tr[yn].to_numpy().astype(int), te[yn].to_numpy().astype(int)
    sc = {m: f(X, w, y, Z, **P[f"{yn}|{m}"]) for m, (f, _) in MODELS.items()}; sc["grf (R)"] = gs[yn].to_numpy()
    scores.update({f"{yn}|{m}": s for m, s in sc.items()})
    g0 = {m: curve(s, u, v) for m, s in sc.items()}; bs = {m: np.zeros((B, 101)) for m in sc}
    for k, ii in enumerate(idx):
        c = np.bincount(ii, minlength=n).astype(float)
        for m, s in sc.items(): bs[m][k] = curve(s, u, v, c)
    qb = {m: np.array([qini(a) for a in b]) * 100 for m, b in bs.items()}; q0 = {m: qini(a) * 100 for m, a in g0.items()}
    for m in sc:
        ab = np.array([area(a) for a in bs[m]]) * 100
        r = dict(outcome=yn, model=m, qini=q0[m], qini_lo=np.quantile(qb[m], .025), qini_hi=np.quantile(qb[m], .975),
                 auuc=area(g0[m]) * 100, auuc_lo=np.quantile(ab, .025), auuc_hi=np.quantile(ab, .975))
        for q in range(10, 101, 10): r[f"gain{q}"] = g0[m][q] * 100
        summ.append(r); lo, hi = np.quantile(bs[m], [.025, .975], axis=0)
        cur += [dict(outcome=yn, model=m, q=q, gain=a * 100, lo=l * 100, hi=h * 100, random=q * g0[m][-1] * 100) for q, a, l, h in zip(GRID, g0[m], lo, hi)]
    ms = [m for m in sc if not m.startswith("Response")]
    D = np.array([qb[m] - qb["Response logit"] for m in ms]); d0 = np.array([q0[m] - q0["Response logit"] for m in ms]); se = D.std(1, ddof=1)
    k = np.quantile(np.abs((D - D.mean(1, keepdims=True)) / se[:, None]).max(0), .95)
    for i, m in enumerate(ms):
        lo, hi = np.quantile(D[i], [.025, .975])
        pair.append(dict(outcome=yn, model=m, diff=d0[i], lo=lo, hi=hi, sim_lo=d0[i] - k * se[i], sim_hi=d0[i] + k * se[i], crit=k))
    if yn == "conversion":
        for ratio in (.0005, .001, C0 / V, .004, .006, .008, .012):
            base = {"all": g0["Response logit"][-1] * V - ratio * V}
            for m in MODELS:
                t = curve(oof[f"{yn}|{m}"].to_numpy(), y, w); q = int(np.argmax(t * V - ratio * V * GRID))
                b = bs[m][:, q] * V - ratio * V * GRID[q]; a = bs[m][:, -1] * V - ratio * V
                prof.append(dict(ratio=ratio, model=m, q=GRID[q], profit=g0[m][q] * V - ratio * V * GRID[q], lo=np.quantile(b, .025), hi=np.quantile(b, .975),
                                 all=base["all"], vs_all=g0[m][q] * V - ratio * V * GRID[q] - base["all"], vs_lo=np.quantile(b - a, .025), vs_hi=np.quantile(b - a, .975)))
    for frac in (.1, .25, .5, 1):
        for rep in range(5):
            i = np.random.default_rng(900 + rep).choice(len(y), int(frac * len(y)), replace=False) if frac < 1 else np.arange(len(y))
            for m in ("S-learner logit", "T-learner logit", "S-learner LightGBM", "Causal forest", "Response logit"):
                if frac == 1: s = sc[m]
                else: s = MODELS[m][0](X[i], w[i], y[i], Z, **P[f"{yn}|{m}"])
                learn.append(dict(outcome=yn, frac=frac, rep=rep, model=m, qini=qini(curve(s, u, v)) * 100))
for nme, t in dict(final_qini=summ, final_vs_response=pair, final_curves=cur, final_profit=prof, final_learning=learn).items():
    pd.DataFrame(t).to_csv(TAB / f"{nme}.csv", index=False)
pd.DataFrame(scores).assign(row_id=te.row_id).to_parquet(ROOT / "data/processed/test_scores.parquet")
pd.set_option("display.width", 250, "display.max_columns", 50)
print(pd.DataFrame(summ).round(4).to_string()); print(pd.DataFrame(pair).round(4).to_string()); print(pd.DataFrame(prof).round(4).to_string())
print(pd.DataFrame(learn).groupby(["outcome", "model", "frac"]).qini.agg(["mean", "std"]).round(3).unstack().to_string())
