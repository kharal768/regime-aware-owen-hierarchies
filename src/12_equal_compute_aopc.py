"""Deletion AOPC of the equal-compute H0 (40 antithetic pairs), runs 0-9, paired with the
ensemble and H0 (8 pairs) from 08_deletion_fidelity.py.
Output: results/equal_compute_aopc.json.   Paper: Table 4.
"""
import numpy as np, json, importlib
from common import *
AN = importlib.import_module('03_analyze_main')
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
def aopc(x, bgs, phi):
    o = np.argsort(-phi)[:10]; Xs = []
    for k in range(1, 11):
        X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, o[:k]] = bgs[:, :, o[:k]]; Xs.append(X)
    return fx(x) - np.asarray(detector.predict(params, jnp.asarray(np.concatenate(Xs)))).mean()
import jax.numpy as jnp
out = {m: np.zeros((10, n)) for m in ['H0x5', 'Ensemble', 'H0']}
for r in range(10):
    run = AN.runs[r]; M, _, _ = AN.method_phis(run); H5 = np.load(f'../results/equal_compute/run_{r:02d}.npy')
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[run['bg_rows'][i]]
        out['H0x5'][r, i] = aopc(x, bgs, H5[i]); out['Ensemble'][r, i] = aopc(x, bgs, M['Ensemble'][i]); out['H0'][r, i] = aopc(x, bgs, M['H0'][i])
per = {k: v.mean(0) for k, v in out.items()}
res = {k: AN.boot_ci(v)[:3] for k, v in per.items()}
res['Ensemble - H0x5'] = AN.paired(per['Ensemble'], per['H0x5']); res['H0x5 - H0'] = AN.paired(per['H0x5'], per['H0'])
json.dump(res, open('../results/equal_compute_aopc.json', 'w'), indent=1); print(json.dumps(res, indent=1))
