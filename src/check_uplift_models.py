"""Verifica sinal e previsão das árvores: dados sintéticos e ajuste no próprio treino."""
import warnings; warnings.filterwarnings("ignore")
import io, contextlib, re, numpy as np
src = open("step5_7_models.py").read().split("summ, pair, curves")[0]
exec(src)
g0 = np.random.default_rng(1); N = 20000; Z = g0.normal(size=(N, 5)); t = g0.binomial(1, 2/3, N)
y = g0.binomial(1, .10 + t * np.where(Z[:, 0] > 0, .12, .02))
Zn = g0.normal(size=(5000, 5))
print("SINTETICO corr(score, efeito real)")
for m, f in MODELS.items(): print(f"  {m:28s}", round(np.corrcoef(f(Z, t, y, Zn), Zn[:, 0] > 0)[0, 1], 2))
yv = d.visit.to_numpy().astype(int)
print("HILLSTROM visita, Qini dentro da amostra (p.p.)")
for m, f in MODELS.items():
    s = f(X, w, yv.copy(), X); print(f"  {m:28s}", round(qini(curve(s, yv, w)) * 100, 3), "valores distintos:", len(np.unique(s)))
