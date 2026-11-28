"""Compute attributions for the 200 explained TEP instances, one stability run per argument.

Per run r: fresh bootstrap background (4 normal windows) and fresh Monte Carlo orderings.
Methods: naive SHAP, H0, oracle, regime hierarchies reg0-3 (K=4, seed 42) and matched
random partitions rnd0-3. Usage: python 02_compute_attributions.py 0 1 ... 19
Output: results/instances.npz, results/probes.npz, results/runs/run_XX.npz.
Paper:  inputs to Tables 3-7 and A.1 and Figures 2-5.
"""
import numpy as np, sys, os, time
from common import *
FEATS = np.arange(52); K = 4; NPAIRS = 8; NB = 4; MS = [4, 8, 12, 16]
lab = regime_labels(K, 42); rlab = random_labels(lab, K)
LIB = {'H0': ward(Xlast, FEATS), 'naive': A.FlatTree(FEATS)}
LIB.update(library(FEATS, lab, K, 'reg')); LIB.update(library(FEATS, rlab, K, 'rnd'))
ORACLE = {f: oracle_tree(f, FEATS) for f in [0] + tep_data.FAULTS}
idx, fault = instances()
os.makedirs('../results/runs', exist_ok=True)
np.savez('../results/instances.npz', idx=idx, fault=fault)
# per-instance probe sets (fixed across runs), one per probe size m
probe = {m: np.stack([np.random.RandomState(1000 + i).choice(52, m, replace=False)
                      for i in range(len(idx))]) for m in MS}

for r in [int(a) for a in sys.argv[1:]]:
    out = f'../results/runs/run_{r:02d}.npz'
    if os.path.exists(out): continue
    t = time.time(); rng = np.random.RandomState(r)
    bg_rows = rng.choice(len(NORMAL_POOL), (len(idx), NB))        # bootstrap draws per instance
    keys = ['naive', 'H0', 'oracle'] + [k for k in LIB if k[:3] in ('reg', 'rnd')]
    PHI = np.zeros((len(idx), len(keys), 52)); FX = np.zeros(len(idx)); V0 = np.zeros(len(idx))
    DA = {m: np.zeros(len(idx)) for m in MS}
    for i, (j, f) in enumerate(zip(idx, fault)):
        x = d['Xte'][j]; bgs = NORMAL_POOL[bg_rows[i]]
        for q, k in enumerate(keys):
            tree = ORACLE[f] if k == 'oracle' else LIB[k]
            PHI[i, q] = A.owen(params, x, bgs, tree, NPAIRS, rng)
        FX[i] = fx(x); V0[i] = v_empty(bgs)
        for m in MS: DA[m][i] = FX[i] - masked_value(x, bgs, probe[m][i])
    np.savez(out, PHI=PHI, keys=keys, FX=FX, V0=V0, bg_rows=bg_rows,
             **{f'DA_m{m}': DA[m] for m in MS})
    print(f'run {r} done in {time.time() - t:.0f}s', flush=True)
np.savez('../results/probes.npz', **{f'm{m}': probe[m] for m in MS})
