"""Coherence with removal by pruning: U is held at background and pruned from the original
trees (H0 and regime hierarchies are not rebuilt), so the relationships among the remaining
sensors are unchanged. Same pairs, backgrounds, probes and noise floor as 04 and 10.
Output: results/coherence_pruned/.   Paper: Table 6, Figure A.1.
"""
import numpy as np, os, time
from common import *
import analysis_utils as V
NP = 16; K = 4
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
run0 = np.load('../results/runs/run_00.npz', allow_pickle=True); bg_rows = run0['bg_rows']
lab = regime_labels(K, 42); pr = np.load('../results/probes.npz')['m8']
F = np.arange(52); LIB = {'H0': ward(Xlast, F)}; LIB.update(library(F, lab, K, 'reg'))
OUT = '../results/coherence_pruned'; os.makedirs(OUT, exist_ok=True)
pairs = [tuple(p) for p in np.load('../results/coherence/pairs.npy')] + [tuple(p) for p in np.load('../results/coherence_important/pairs.npy')]
for T, U in pairs:
    f = f'{OUT}/minus_{U}.npz'
    if os.path.exists(f): continue
    feats = np.array([s for s in F if s != U]); rng = np.random.RandomState(100 + U); t = time.time()
    lib = {'naive': A.FlatTree(feats)}; lib.update({k: V.Pruned(v, [U]) for k, v in LIB.items()})
    ks = list(lib); PHI = np.zeros((n, len(ks), 52)); FX = np.zeros(n); V0 = np.zeros(n); DA = np.zeros(n)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[bg_rows[i]]
        for q, k in enumerate(ks): PHI[i, q] = A.owen(params, x, bgs, lib[k], NP, rng)
        P = [p for p in pr[i] if p != U]; FX[i] = masked_value(x, bgs, [U]); V0[i] = v_empty(bgs)
        DA[i] = FX[i] - masked_value(x, bgs, P + [U])
    np.savez(f, PHI=PHI, keys=ks, FX=FX, V0=V0, DA=DA); print('pruned minus', U, round(time.time() - t), flush=True)
