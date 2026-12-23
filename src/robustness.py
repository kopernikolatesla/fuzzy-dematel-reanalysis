"""Robustness checks added in v1.1.0: threshold sensitivity of the six expert diagnostics and
Figure 2 (dataset D1: range over computation routes against correcting or removing diagnosed experts).
Run: python src/robustness.py   (writes to results/)"""
import os, sys, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from routes import run
from load import load_all, aggregate
RES = os.path.join(os.path.dirname(HERE), 'results'); os.makedirs(RES, exist_ok=True)


def diag(d, le=0.5, sl=0.25, dis=0.1, nd=0.10, mir=0.5, ch=0.25):
    """Flagged experts, flagged pairs and chain flag for one dataset under the given thresholds."""
    x = d['codes'].astype(float); K, n, _ = x.shape; m = ~np.eye(n, dtype=bool) & (x.min(0) >= 0)
    cr = lambda a, b: np.nan if a[m].std() == 0 or b[m].std() == 0 else np.corrcoef(a[m], b[m])[0, 1]
    mean = np.array([x[k][m].mean() for k in range(K)]); med = np.median(mean)
    ex = set()
    for k in range(K):
        r = cr(x[k], x[[j for j in range(K) if j != k]].mean(0))
        if mean[k] < le * med or x[k][m].std() < sl or np.isnan(r) or r < dis: ex.add(k + 1)
    pairs, cons, diffs = set(), [], []
    for a in range(K):
        for b in range(a + 1, K):
            df = (x[a] != x[b])[m].mean(); ra, rt = cr(x[a], x[b]), cr(x[a].T, x[b]); diffs.append(df)
            if df < nd or (not np.isnan(rt) and rt - ra > mir and rt > 0.5): pairs.add((a + 1, b + 1))
            if b == a + 1 and df < ch: cons.append((a + 1, b + 1))
    return ex, pairs, (len(cons) >= 3 and np.median(diffs) > 0.4)


def threshold_sensitivity(D):
    base = dict(le=0.5, sl=0.25, dis=0.1, nd=0.10, mir=0.5, ch=0.25)
    grid = dict(le=[0.4, 0.6], sl=[0.15, 0.35], dis=[0.0, 0.2], nd=[0.05, 0.15], mir=[0.4, 0.6], ch=[0.20, 0.30])
    EL = [d for d in D if d['codes'] is not None]
    def row(name, value, p):
        R = {d['ref']: diag(d, **p) for d in EL}
        return dict(parameter=name, value=value, datasets_with_finding=sum(bool(e or q or c) for e, q, c in R.values()),
                    experts_flagged=sum(len(e) for e, _, _ in R.values()), pairs_flagged=sum(len(q) for _, q, _ in R.values()),
                    chains=sum(bool(c) for *_, c in R.values()), datasets=','.join(k for k, (e, q, c) in R.items() if e or q or c),
                    experts=';'.join(f'{k}:{sorted(e)}' for k, (e, _, _) in R.items() if e))
    rows = [row('base', '', base)]
    for k, vals in grid.items():
        for v in vals:
            p = dict(base); p[k] = v; rows.append(row(k, v, p))
    return pd.DataFrame(rows)


def figure2(D):
    d = [x for x in D if x['ref'] == 'D1'][0]; E = d['E']
    sc = lambda o, r: o[r]['E'] / np.abs(o[r]['E']).max()
    o = run(aggregate(E)); routes = ['P0', 'P1', 'P2', 'P3', 'P4', 'P5']; S = np.array([sc(o, r) for r in routes])
    E7 = E.copy(); E7[6] = E[6].transpose(1, 0, 2)
    F = pd.DataFrame(dict(criterion=d['labels'], P0=S[0], route_min=S.min(0), route_max=S.max(0),
                          E7_transposed=sc(run(aggregate(E7)), 'P0'), E4E7_removed=sc(run(aggregate(np.delete(E, [3, 6], 0))), 'P0')))
    summ = dict(mean_route_band=float((F.route_max - F.route_min).mean()),
                mean_shift_E7_transposed=float((F.E7_transposed - F.P0).abs().mean()),
                mean_shift_E4E7_removed=float((F.E4E7_removed - F.P0).abs().mean()))
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    G = F.sort_values('P0').reset_index(drop=True); y = np.arange(len(G))
    fig, ax = plt.subplots(figsize=(6.2, 5.0), dpi=300); ax.axvline(0, color='#555', lw=.8)
    ax.hlines(y, G.route_min, G.route_max, color='#9aa5b1', lw=5, alpha=.7, label='range over routes P0–P5 (full panel)')
    ax.scatter(G.P0, y, c='k', s=14, zorder=3, label='P0, full panel')
    ax.scatter(G.E7_transposed, y, c='#b91c1c', marker='s', s=16, zorder=3, label='P0, E7 transposed')
    ax.scatter(G.E4E7_removed, y, facecolors='none', edgecolors='#d97706', marker='o', s=22, zorder=3, label='P0, E4 and E7 removed')
    ax.set_yticks(y); ax.set_yticklabels(G.criterion, fontsize=7); ax.tick_params(axis='x', labelsize=7); ax.set_xlim(-1.05, 1.05)
    ax.set_xlabel('Relation score D−R, scaled by the largest |D−R| in the run', fontsize=8)
    ax.text(-1.0, len(G) - .3, 'effect ←', fontsize=7, color='#555'); ax.text(0.78, len(G) - .3, '→ cause', fontsize=7, color='#555')
    for s in ['top', 'right']: ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=2)
    plt.tight_layout(); plt.savefig(os.path.join(RES, 'Figure2.png'))
    return F, summ


if __name__ == '__main__':
    D = load_all()
    T = threshold_sensitivity(D); T.to_csv(os.path.join(RES, 'threshold_sensitivity.csv'), index=False)
    F, summ = figure2(D); F.to_csv(os.path.join(RES, 'figure2_data.csv'), index=False)
    print(T[['parameter', 'value', 'datasets_with_finding', 'experts_flagged', 'pairs_flagged', 'chains']].to_string(index=False)); print(summ)
