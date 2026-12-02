import numpy as np, pandas as pd
def estimate(Z, t, y, wt=None, G=100, seed=0):
    """Momentos corrigidos por ruído + jackknife por grupos. Z sem constante."""
    n = len(y); wt = np.ones(n) if wt is None else wt
    g = np.random.default_rng(seed).permutation(n) % G
    Z = np.column_stack([np.ones(n), Z - Z.mean(0)]).astype(float); k = Z.shape[1]
    A = np.zeros((2, G, k, k)); b = np.zeros((2, G, k)); Sg = np.zeros((G, k, k)); ng = np.bincount(g, minlength=G)
    for h in range(G):
        q = g == h; Sg[h] = Z[q].T @ Z[q]
        for a in (0, 1):
            m = q & (t == a); W = Z[m] * wt[m][:, None]; A[a, h] = W.T @ Z[m]; b[a, h] = W.T @ y[m]
    AT, bT, ST = A.sum(1), b.sum(1), Sg.sum(0)
    V = []
    for a in (0, 1):
        m = t == a; inv = np.linalg.pinv(AT[a]); r = (y[m] - Z[m] @ (inv @ bT[a])) * wt[m]; U = Z[m] * r[:, None]; V.append(inv @ (U.T @ U) @ inv)
    def mom(AA, bb, S, f):
        a0, a1 = (np.linalg.pinv(AA[j]) @ bb[j] for j in (0, 1)); d = a1 - a0; mu = S[0] ; S2 = S - np.outer(mu, mu)
        T0, T1 = np.trace(S2 @ V[0]) * f, np.trace(S2 @ V[1]) * f
        return np.array([a0 @ S2 @ a0 - T0, d @ S2 @ d - T0 - T1, d @ S2 @ a0 + T0, d @ mu])
    full = mom(AT, bT, ST / n, 1.); J = np.array([mom(AT - A[:, h], bT - b[:, h], (ST - Sg[h]) / (n - ng[h]), G / (G - 1)) for h in range(G)])
    cov = (G - 1) / G * (J - J.mean(0)).T @ (J - J.mean(0)); se = np.sqrt(np.diag(cov)); V0, Vt, C, ate = full
    out = dict(V0=V0, Vt=Vt, C=C, ate=ate, seC=se[2], zC=C / se[2], zVt=Vt / se[1], zV0=V0 / se[0], ident=bool(V0 - 1.645 * se[0] > 0 and Vt - 1.645 * se[1] > 0))
    if out["ident"]:
        r = C / np.sqrt(V0 * Vt); gr = np.array([-r / (2 * V0), -r / (2 * Vt), 1 / np.sqrt(V0 * Vt), 0]); s = np.sqrt(gr @ cov @ gr)
        c = np.sqrt(Vt) / ate; gc = np.array([0, c / (2 * Vt), 0, -c / ate]); sc = np.sqrt(gc @ cov @ gc)
        out.update(rho=r, rho_lo=r - 1.96 * s, rho_hi=r + 1.96 * s, cv=c, cv_lo=c - 1.96 * sc, cv_hi=c + 1.96 * sc)
    return out
