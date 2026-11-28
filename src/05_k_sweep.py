"""Number-of-regimes sweep: K=3,5,6 (seed 42) and a second K=4 solution (seed 0), runs 0-9,
reusing each run's background draws, H0 attributions and probe responses.
Output: results/ksweep/.   Paper: Section 6.5 (number of regimes).
"""
import numpy as np, os, sys, time
from common import *
FEATS = np.arange(52); NPAIRS = 8
I = np.load('../results/instances.npz'); idx, fault = I['idx'], I['fault']
LIBS = {}
for K, s, tag in [(3, 42, 'K3'), (5, 42, 'K5'), (6, 42, 'K6')]:
    LIBS[tag] = library(FEATS, regime_labels(K, s), K, tag + '_')
os.makedirs('../results/ksweep', exist_ok=True)
for r in range(5):
    out = f'../results/ksweep/run_{r:02d}.npz'
    if os.path.exists(out): continue
    t = time.time(); base = np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True)
    rng = np.random.RandomState(500 + r); keys = [k for L in LIBS.values() for k in L]
    PHI = np.zeros((len(idx), len(keys), 52))
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[base['bg_rows'][i]]
        for q, k in enumerate(keys):
            PHI[i, q] = A.owen(params, x, bgs, LIBS[k.split('_')[0]][k], NPAIRS, rng)
    np.savez(out, PHI=PHI, keys=keys); print('ksweep run', r, round(time.time() - t), 's', flush=True)
