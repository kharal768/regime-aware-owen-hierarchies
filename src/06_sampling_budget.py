"""Sampling-budget check: 32 instead of 8 antithetic pairs (Monte Carlo noise reduced 4x);
60 instances (every third of the 200, preserving strata), runs 0-5, same backgrounds.
Output: results/budget/.   Paper: Table A.2.
"""
import numpy as np, os, time
from common import *
FEATS = np.arange(52); K = 4; NPAIRS = 32
I = np.load('../results/instances.npz'); sub = np.arange(0, 200, 3)[:60]
idx, fault = I['idx'][sub], I['fault'][sub]
lab = regime_labels(K, 42); rlab = random_labels(lab, K)
LIB = {'naive': A.FlatTree(FEATS), 'H0': ward(Xlast, FEATS)}
LIB.update(library(FEATS, lab, K, 'reg')); LIB.update(library(FEATS, rlab, K, 'rnd'))
ORACLE = {f: oracle_tree(f, FEATS) for f in [0] + tep_data.FAULTS}
os.makedirs('../results/budget', exist_ok=True)
for r in range(6):
    out = f'../results/budget/run_{r:02d}.npz'
    if os.path.exists(out): continue
    t = time.time(); base = np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True); rng = np.random.RandomState(900 + r)
    keys = ['naive', 'H0', 'oracle'] + [k for k in LIB if k[:3] in ('reg', 'rnd')]
    PHI = np.zeros((len(idx), len(keys), 52))
    for i, (j, f) in enumerate(zip(idx, fault)):
        x = d['Xte'][j]; bgs = NORMAL_POOL[base['bg_rows'][sub[i]]]
        for q, k in enumerate(keys): PHI[i, q] = A.owen(params, x, bgs, ORACLE[f] if k == 'oracle' else LIB[k], NPAIRS, rng)
    np.savez(out, PHI=PHI, keys=keys, sub=sub); print('budget run', r, round(time.time() - t), 's', flush=True)
