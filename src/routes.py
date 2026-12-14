"""Six computation routes for TFN-based fuzzy DEMATEL.

P0 (reference): common normalisation by the largest row/column sum of the upper matrix,
component-wise total relation, CFCS defuzzification of T (Lin & Wu 2008; Opricovic & Tzeng 2003).
P1 separate normalisation per component; P2 row-sum-only constant; P3 defuzzify first, then crisp
DEMATEL; P4 graded mean (l+4m+u)/6 instead of CFCS; P5 fuzzy D and R, CFCS on D+R and D-R.
All functions work on a leading batch axis B."""
import numpy as np

SCALES = {'A': np.array([[0, 0, .25], [0, .25, .5], [.25, .5, .75], [.5, .75, 1], [.75, 1, 1]]),  # Li (1999)
          'B': np.array([[0, .1, .3], [.1, .3, .5], [.3, .5, .7], [.5, .7, .9], [.7, .9, 1]])}


def cfcs(T):  # T: (B, ..., 3); min l / max u over each replicate's whole matrix
    l, m, u = T[..., 0], T[..., 1], T[..., 2]
    ax = tuple(range(1, l.ndim))
    lo = l.min(axis=ax, keepdims=True); hi = u.max(axis=ax, keepdims=True)
    d = np.where(hi - lo > 0, hi - lo, 1)
    xl, xm, xr = (l - lo) / d, (m - lo) / d, (u - lo) / d
    xls = xm / (1 + xm - xl); xrs = xr / (1 + xr - xm)
    x = (xls * (1 - xls) + xrs ** 2) / (1 - xls + xrs)
    return lo + x * d


def total(X):
    n = X.shape[-1]
    return X @ np.linalg.inv(np.eye(n) - X)


def maxsum(A):
    return np.maximum(A.sum(2).max(1), A.sum(1).max(1))[:, None, None]


def outputs(C):
    D, R = C.sum(2), C.sum(1)
    return dict(P=D + R, E=D - R)


def outputs_fuzzy(T):
    D, R = T.sum(2), T.sum(1)
    Ef = np.stack([D[..., 0] - R[..., 2], D[..., 1] - R[..., 1], D[..., 2] - R[..., 0]], -1)
    return dict(P=cfcs(D + R), E=cfcs(Ef))


def pipelines(Z):  # Z: (B,n,n,3) aggregated fuzzy direct-relation matrix
    L, M, U = Z[..., 0], Z[..., 1], Z[..., 2]
    out = {}
    k = maxsum(U)
    T0 = np.stack([total(L / k), total(M / k), total(U / k)], -1)
    out['P0'] = cfcs(T0)
    T1 = np.stack([total(L / maxsum(L)), total(M / maxsum(M)), total(U / maxsum(U))], -1)
    out['P1'] = cfcs(T1)
    kr = U.sum(2).max(1)[:, None, None]
    out['P2'] = cfcs(np.stack([total(L / kr), total(M / kr), total(U / kr)], -1))
    Zc = cfcs(Z)
    out['P3'] = total(Zc / maxsum(Zc))
    out['P4'] = (T0 * np.array([1, 4, 1])).sum(-1) / 6
    out['P5'] = T0
    return out


def run(Z):
    """Z: (n,n,3). Returns {route: dict(P=prominence, E=relation)} as 1-D arrays."""
    C = pipelines(Z[None])
    res = {p: outputs(C[p]) for p in ['P0', 'P1', 'P2', 'P3', 'P4']}
    res['P5'] = outputs_fuzzy(C['P5'])
    return {p: {k: v[0] for k, v in r.items()} for p, r in res.items()}
