"""Teste de fumaça: treina cada biblioteca em dados sintéticos."""
from importlib.metadata import version
import numpy as np
from lightgbm import LGBMClassifier
for p in "pandas scikit-learn statsmodels lightgbm xgboost causalml econml scikit-uplift".split():
    print(p, version(p))
g = np.random.default_rng(0); n = 4000
X = g.normal(size=(n, 4)); w = g.integers(0, 2, n)
y = g.binomial(1, 0.2 + 0.2 * w * (X[:, 0] > 0))
def causalml_tree():
    from causalml.inference.tree import UpliftRandomForestClassifier
    m = UpliftRandomForestClassifier(n_estimators=10, control_name="c", random_state=0)
    m.fit(X, np.where(w == 1, "t", "c"), y); return m.predict(X).ravel()
def causalml_t():
    from causalml.inference.meta import BaseTClassifier
    return BaseTClassifier(LGBMClassifier(verbose=-1), control_name=0).fit_predict(X, w, y).ravel()
def econml_cf():
    from econml.grf import CausalForest
    return CausalForest(n_estimators=40, random_state=0).fit(X, w, y).predict(X).ravel()
def sklift_solo():
    from sklift.models import SoloModel
    from sklift.metrics import qini_auc_score
    s = SoloModel(LGBMClassifier(verbose=-1)).fit(X, y, w).predict(X)
    qini_auc_score(y, s, w); return s
for f in (causalml_tree, causalml_t, econml_cf, sklift_solo):
    try: print("OK  ", f.__name__, "corr com efeito real:", round(np.corrcoef(f(), X[:, 0] > 0)[0, 1], 2))
    except Exception as e: print("FALHA", f.__name__, type(e).__name__, str(e)[:200])
