"""Loads the thirteen datasets from data/ (see data/datasets.json for sources and licences)."""
import os, json, csv, numpy as np
from routes import SCALES
DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')


def load_all():
    meta = json.load(open(os.path.join(DATA, 'datasets.json'), encoding='utf-8'))
    out = []
    for m in meta:
        lab = m['labels']; ix = {x: i for i, x in enumerate(lab)}; n = len(lab)
        rows = list(csv.DictReader(open(os.path.join(DATA, m['file']), encoding='utf-8')))
        if m['type'] == 'expert codes':
            K = m['K']; c = np.zeros((K, n, n), int)
            for r in rows:
                c[int(r['expert']) - 1, ix[r['from']], ix[r['to']]] = int(r['code'])
            sc = SCALES[m['scale']]
            E = np.where((c >= 0)[..., None], sc[np.clip(c, 0, 4)], 0.0)  # code -1 (not rated) -> crisp zero
            i = np.arange(n); E[:, i, i, :] = 0
            out.append(dict(m, codes=c, E=E, Z=None))
        else:
            Z = np.zeros((n, n, 3))
            for r in rows:
                Z[ix[r['from']], ix[r['to']]] = [float(r['l']), float(r['m']), float(r['u'])]
            out.append(dict(m, codes=None, E=None, Z=Z))
    return out


def aggregate(E):
    Z = E.mean(0).copy(); i = np.arange(Z.shape[0]); Z[i, i] = 0
    return Z
