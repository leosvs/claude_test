import os; os.environ["OMP_NUM_THREADS"] = "1"; os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
import time; from joblib import Parallel, delayed
from common import *
def job(form, cv, rho, rate, rep):
    import simulate as s; from rho import estimate
    p0, p1, tau = s.truth(form, cv, rho, rate); r = np.random.default_rng([rep, int(rate * 1e4), int(cv * 100), int(rho * 100) + 100, form == "linear", 7])
    n = len(p0); t = r.binomial(1, 2 / 3, n); y = r.binomial(1, np.where(t, p1, p0)).astype(float)
    e = estimate(s.X, t, y, seed=rep); return dict(form=form, cv0=cv, rho0=rho, rate=rate, rep=rep, true_rho=np.corrcoef(tau, p0)[0, 1], true_cv=tau.std() / tau.mean(), **e)
if __name__ == "__main__":
    import rho_validate as v, sys
    N = 2 if "smoke" in sys.argv else 200; z = time.time()
    jobs = [(f, c, r, p, k) for f in ("linear", "nonlinear") for c in (.25, .5, 1) for r in (-.5, 0., .5, .9) for p in (.005, .05, .15) for k in range(N)]
    d = pd.DataFrame(Parallel(n_jobs=6)(delayed(v.job)(*j) for j in jobs)); print(len(d), round(time.time() - z), "s")
    if N > 2:
        d.to_parquet(ROOT / "results/rho_validation.parquet")
        d["cover"] = ((d.rho_lo <= d.true_rho) & (d.rho_hi >= d.true_rho)).where(d.ident).astype(float); d["width"] = d.rho_hi - d.rho_lo
        d["bias"] = d.rho - d.true_rho; d["signC"] = np.where(d.zC.abs() > 1.96, np.sign(d.C), 0); d["cpos"] = d.signC == 1; d["cneg"] = d.signC == -1
        R = d.groupby(["form", "rate", "cv0", "rho0"]).agg(true_rho=("true_rho", "mean"), ident=("ident", "mean"), rho=("rho", "median"), bias=("bias", "median"), cover=("cover", "mean"), width=("width", "median"), Cpos=("cpos", "mean"), Cneg=("cneg", "mean"))
        R.to_csv(TAB / "rho_validation.csv"); print(R.round(2).to_string()); print(d.groupby(["form", "rate"])[["ident", "cover"]].mean().round(3))
