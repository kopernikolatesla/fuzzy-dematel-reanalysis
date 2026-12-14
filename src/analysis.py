"""Reproduces every number, table and the figure of the paper. Run: python src/analysis.py"""
import os, sys, json, itertools, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from routes import run
from load import load_all, aggregate
from scipy.stats import spearmanr
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
os.makedirs(RES, exist_ok=True)
FLAG_ROUTES = ['P1', 'P3', 'P4', 'P5']


def loo(E, g0, route='P0'):
    f = np.zeros(len(g0))
    for k in range(E.shape[0]):
        f += np.sign(run(aggregate(np.delete(E, k, 0)))[route]['E']) != g0
    return f


def criteria_table(D):
    rows, cases = [], []
    for d in D:
        Z = aggregate(d['E']) if d['E'] is not None else d['Z']
        o = run(Z); rel = o['P0']['E']; g = np.sign(rel); n = len(rel)
        fl = {p: np.sign(o[p]['E']) != g for p in ['P1', 'P2', 'P3', 'P4', 'P5']}
        K = d['K'] or 0
        lo = loo(d['E'], g) / K if K else np.full(n, np.nan)
        rs = np.abs(rel) / np.abs(rel).max()
        rho = min(spearmanr(o['P0']['P'], o[p]['P']).correlation for p in ['P1', 'P2', 'P3', 'P4', 'P5'])
        t0 = set(np.argsort(-o['P0']['P'])[:3]); top_same = all(set(np.argsort(-o[p]['P'])[:3]) == t0 for p in o)
        for i in range(n):
            rows.append(dict(dataset=d['ref'], name=d['name'], criterion=d['labels'][i], K=K, n=n, rel_P0=rel[i],
                             prom_P0=o['P0']['P'][i], rel_scaled=rs[i], **{f'flag_{p}': int(fl[p][i]) for p in fl},
                             flag_main=int(fl['P1'][i] or fl['P3'][i] or fl['P4'][i]),
                             flag_any=int(any(fl[p][i] for p in FLAG_ROUTES)), loo_rate=lo[i]))
        cases.append(dict(dataset=d['ref'], name=d['name'], K=K, n=n, **{f'n_{p}': int(fl[p].sum()) for p in fl},
                          route_flagged=int(np.any([fl[p] for p in FLAG_ROUTES], 0).sum()),
                          loo_sensitive=(int((lo > 0).sum()) if K else None), min_rank_rho=round(rho, 3), top3_same=top_same))
    return pd.DataFrame(rows), pd.DataFrame(cases)


def auc(score, y):
    pos, neg = score[y == 1], score[y == 0]
    return float(np.mean([(a > b) + 0.5 * (a == b) for a, b in itertools.product(pos, neg)]))


def diagnostics(D):
    R, P = [], []
    for d in D:
        if d['codes'] is None: continue
        x = d['codes'].astype(float); K, n, _ = x.shape; m = ~np.eye(n, dtype=bool) & (x.min(0) >= 0)
        cr = lambda a, b: np.nan if a[m].std() == 0 or b[m].std() == 0 else np.corrcoef(a[m], b[m])[0, 1]
        mean = np.array([x[k][m].mean() for k in range(K)]); med = np.median(mean)
        for k in range(K):
            o = x[[j for j in range(K) if j != k]].mean(0); r = cr(x[k], o)
            R.append(dict(dataset=d['ref'], expert=k + 1, mean_code=mean[k], sd_code=x[k][m].std(), r_others=r, r_others_T=cr(x[k].T, o),
                          low_engagement=mean[k] < 0.5 * med, straight_line=x[k][m].std() < 0.25, disagreement=bool(np.isnan(r) or r < 0.1)))
        for a in range(K):
            for b in range(a + 1, K):
                diff = (x[a] != x[b])[m].mean(); ra, rt = cr(x[a], x[b]), cr(x[a].T, x[b])
                P.append(dict(dataset=d['ref'], a=a + 1, b=b + 1, share_cells_differ=diff, r=ra, r_transposed=rt,
                              near_duplicate=diff < 0.10, mirror=bool(not np.isnan(rt) and rt - ra > 0.5 and rt > 0.5)))
    R, P = pd.DataFrame(R), pd.DataFrame(P)
    chains = []
    for ds, g in P.groupby('dataset'):
        cons = g[(g.b == g.a + 1) & (g.share_cells_differ < 0.25)]
        if len(cons) >= 3 and g.share_cells_differ.median() > 0.4:
            chains.append(dict(dataset=ds, pairs=[f'E{a}-E{b}' for a, b in zip(cons.a, cons.b)]))
    return R, P, chains


def effects(D):
    by = {d['ref']: d for d in D}
    def summary(E, labels):
        o = run(aggregate(E)); g = np.sign(o['P0']['E'])
        return g, labels[int(np.argmax(o['P0']['P']))]
    out = []
    scen = [('D1', 'transpose E7', None, [6]), ('D1', 'remove E4 and E7', [3, 6], None), ('D5', 'remove E3', [2], None),
            ('D7', 'remove R6', [5], None), ('D7', 'remove R2, R6, R8', [1, 5, 7], None), ('D6', 'remove E7', [6], None)]
    for ds, label, drop, transp in scen:
        d = by[ds]; E = d['E']; g0, t0 = summary(E, d['labels'])
        E2 = E.copy()
        if transp:
            for k in transp: E2[k] = E[k].transpose(1, 0, 2)
        if drop: E2 = np.delete(E2, drop, 0)
        g, t = summary(E2, d['labels'])
        out.append(dict(dataset=ds, action=label, criteria_changing_group=int((g != g0).sum()), n=len(g0), top_before=t0, top_after=t))
    return pd.DataFrame(out)


def validate_tyre(D):
    d = [x for x in D if x['ref'] == 'D10'][0]
    g = np.sign(run(aggregate(d['E']))['P3']['E'])
    f = loo(d['E'], g, 'P3')
    authors = {'B8': 6, 'B14': 3}  # LOEO_RminusC sheet of the authors' workbook; all other barriers 0
    ok = all(int(f[d['labels'].index(k)]) == v for k, v in authors.items()) and int(f.sum()) == sum(authors.values())
    return dict(B8=int(f[d['labels'].index('B8')]), B14=int(f[d['labels'].index('B14')]), others=int(f.sum()) - 9, matches_authors=ok,
                cause_group=[d['labels'][i] for i in np.where(g > 0)[0]])


def figure(C, cs, path):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    x = C[C.K > 0]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
    cat = np.where(x.flag_main == 1, 'P1/P3/P4 flag', np.where(x.flag_P5 == 1, 'P5-only flag', 'not flagged'))
    st = {'not flagged': ('#9aa5b1', 'o', 14, .55), 'P5-only flag': ('#d97706', '^', 36, .9), 'P1/P3/P4 flag': ('#b91c1c', 's', 36, .95)}
    for k, (c, mk, s, a) in st.items():
        q = x[cat == k]; ax[0].scatter(q.rel_scaled, q.loo_rate, c=c, marker=mk, s=s, alpha=a, label=f'{k} (n={len(q)})', edgecolors='none')
    ax[0].set_xscale('symlog', linthresh=0.01); ax[0].set_xlim(-0.001, 1.05)
    ax[0].set_xlabel('|D−R| / max |D−R| within dataset (P0)'); ax[0].set_ylabel('Share of leave-one-expert-out removals\nthat flip the cause/effect sign')
    ax[0].legend(frameon=False, fontsize=8, loc='upper right'); ax[0].set_title(f'(a) {len(x)} criteria in {x.dataset.nunique()} datasets with expert-level data', fontsize=10, loc='left')
    c = cs[cs.K > 0].sort_values('n'); y = np.arange(len(c))
    ax[1].barh(y - .2, c.loo_sensitive.astype(int), height=.4, color='#9aa5b1', label='LOO-sensitive criteria')
    ax[1].barh(y + .2, c.route_flagged, height=.4, color='#b91c1c', label='route-flagged criteria')
    ax[1].set_yticks(y); ax[1].set_yticklabels([f'{a} {nm[:26]} (K={k}, n={n})' for a, nm, k, n in zip(c.dataset, c.name, c.K, c.n)], fontsize=7.5)
    ax[1].set_xlabel('Number of criteria'); ax[1].legend(frameon=False, fontsize=8, loc='lower right'); ax[1].set_title('(b) Per dataset', fontsize=10, loc='left')
    for a in ax:
        for s in ['top', 'right']: a.spines[s].set_visible(False)
    plt.tight_layout(); plt.savefig(path)


if __name__ == '__main__':
    D = load_all()
    C, cs = criteria_table(D); C.to_csv(os.path.join(RES, 'criteria.csv'), index=False); cs.to_csv(os.path.join(RES, 'datasets_summary.csv'), index=False)
    x = C[C.K > 0].copy(); x['loo_sensitive'] = (x.loo_rate > 0).astype(int)
    S = dict(n_datasets=len(cs), n_criteria=len(C), n_expert_level_datasets=int((cs.K > 0).sum()), n_experts=int(cs.K.sum()), n_criteria_expert_level=len(x),
             route_flagged=int(C.flag_any.sum()), route_flagged_P5_only=int(((C.flag_P5 == 1) & (C.flag_main == 0)).sum()),
             datasets_without_flags=int((cs.route_flagged == 0).sum()), min_rank_rho=float(cs.min_rank_rho.min()), top3_same_datasets=int(cs.top3_same.sum()),
             flagged_rel_scaled_median=float(C[C.flag_any == 1].rel_scaled.median()), flagged_rel_scaled_max=float(C[C.flag_any == 1].rel_scaled.max()),
             unflagged_rel_scaled_median=float(C[C.flag_any == 0].rel_scaled.median()),
             crosstab=pd.crosstab(np.where(x.flag_main == 1, 'P1/P3/P4', np.where(x.flag_P5 == 1, 'P5 only', 'none')), x.loo_sensitive).to_dict(),
             precision=float(x[x.flag_any == 1].loo_sensitive.mean()), recall=float(x[x.loo_sensitive == 1].flag_any.mean()),
             mean_loo_flagged=float(x[x.flag_any == 1].loo_rate.mean()), mean_loo_unflagged=float(x[x.flag_any == 0].loo_rate.mean()),
             share_loo_below_005=float(x[x.rel_scaled < .05].loo_sensitive.mean()), n_below_005=int((x.rel_scaled < .05).sum()),
             share_loo_above_005=float(x[x.rel_scaled >= .05].loo_sensitive.mean()), auc=auc(-x.rel_scaled.values, x.loo_sensitive.values))
    R, P, chains = diagnostics(D); R.to_csv(os.path.join(RES, 'expert_diagnostics.csv'), index=False); P.to_csv(os.path.join(RES, 'pair_diagnostics.csv'), index=False)
    S['diagnostic_flags'] = dict(experts=R[R.low_engagement | R.straight_line | R.disagreement][['dataset', 'expert']].values.tolist(),
                                 pairs=P[P.near_duplicate | P.mirror][['dataset', 'a', 'b']].values.tolist(), chains=chains)
    eff = effects(D); eff.to_csv(os.path.join(RES, 'expert_effects.csv'), index=False)
    S['tyre_validation'] = validate_tyre(D)
    json.dump(S, open(os.path.join(RES, 'summary.json'), 'w'), indent=1, default=str)
    figure(C, cs, os.path.join(RES, 'Figure1.png'))
    print(json.dumps({k: v for k, v in S.items() if k != 'diagnostic_flags'}, indent=1, default=str)); print(eff.to_string(index=False))
