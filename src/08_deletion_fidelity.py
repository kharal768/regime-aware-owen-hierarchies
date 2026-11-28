"""Deletion fidelity (AOPC). Sensors are set to background in decreasing order of
attribution; AOPC = mean over k=1..10 of f(x) - v(D minus top-k). Runs 0-9, run backgrounds.
Output: results/deletion_fidelity.json, deletion_per_instance.npz.
Paper:  Figure 2(b), Table 3 (AOPC column).
"""
import numpy as np, json, jax.numpy as jnp, importlib
from common import *
AN = importlib.import_module('03_analyze_main')
I = np.load('../results/instances.npz'); idx, fault = I['idx'], I['fault']; n = len(idx); KMAX = 10
def aopc(x, bgs, phi):
    order = np.argsort(-phi)[:KMAX]; Xs = []
    for k in range(1, KMAX + 1):
        X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, order[:k]] = bgs[:, :, order[:k]]; Xs.append(X)
    z = np.asarray(detector.predict(params, jnp.asarray(np.concatenate(Xs)))).reshape(KMAX, len(bgs)).mean(1)
    return fx(x) - z.mean()
methods = ['naive', 'H0', 'oracle', 'Selected', 'Ensemble', 'Rnd-Selected', 'Rnd-Ensemble']
A_ = {m: np.zeros((10, n)) for m in methods + ['Random order']}
for r in range(10):
    run = AN.runs[r]; M, _, _ = AN.method_phis(run)
    rng = np.random.RandomState(77 + r)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[run['bg_rows'][i]]
        for m in methods: A_[m][r, i] = aopc(x, bgs, M[m][i])
        A_['Random order'][r, i] = aopc(x, bgs, rng.rand(52))
    print('run', r, flush=True)
per = {m: v.mean(0) for m, v in A_.items()}
res = {'aopc': {m: AN.boot_ci(per[m])[:3] for m in per},
       'aopc_alarms': {m: float(per[m][fault > 0].mean()) for m in per},
       'paired': {f'{a} - {b}': AN.paired(per[a], per[b]) for a, b in
                  [('Ensemble', 'H0'), ('Selected', 'H0'), ('oracle', 'H0'), ('naive', 'H0'), ('Rnd-Ensemble', 'H0'), ('Ensemble', 'Rnd-Ensemble')]}}
np.savez('../results/deletion_per_instance.npz', **per)
res['paired_all'] = {f'{a} - {b}': AN.paired(per[a], per[b]) for a, b in [('Ensemble','H0'),('Selected','H0'),('Ensemble','oracle'),('Selected','oracle'),('Ensemble','naive'),('Ensemble','Selected'),('Ensemble','Rnd-Ensemble'),('Rnd-Ensemble','H0'),('oracle','H0'),('naive','H0')]}
json.dump(res, open('../results/deletion_fidelity.json', 'w'), indent=1); print(json.dumps(res, indent=1))
