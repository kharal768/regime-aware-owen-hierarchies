"""Coherence under sensor removal, hierarchies rebuilt (low-importance removed sensor U).

All 200 instances, 5 target/removed pairs. Full universe (52 sensors) versus U removed
(U held at background; every hierarchy rebuilt over the remaining 51). A second
independent full-universe computation gives the Monte Carlo noise floor.
Output: results/coherence/.   Paper: Table 6, Figure A.1.
"""
import numpy as np, os, sys, time
from common import *
NP = 16; K = 4
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
run0 = np.load('../results/runs/run_00.npz', allow_pickle=True); bg_rows = run0['bg_rows']
keys0 = list(run0['keys']); h0 = np.abs(run0['PHI'][:, keys0.index('H0')]).mean(0)
rank = np.argsort(-h0); PAIRS = [(int(rank[a]), int(rank[51 - a])) for a in [0, 2, 4, 6, 8]]
lab = regime_labels(K, 42); pr = np.load('../results/probes.npz')['m8']
OUT = '../results/coherence'; os.makedirs(OUT, exist_ok=True)

def compute(feats, removed, tag, seed):
    f = f'{OUT}/{tag}.npz'
    if os.path.exists(f): return
    t = time.time(); rng = np.random.RandomState(seed)
    lib = {'naive': A.FlatTree(feats), 'H0': ward(Xlast, feats)}; lib.update(library(feats, lab, K, 'reg'))
    ks = list(lib); PHI = np.zeros((n, len(ks), 52)); FX = np.zeros(n); V0 = np.zeros(n); DA = np.zeros(n)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[bg_rows[i]]
        for q, k in enumerate(ks): PHI[i, q] = A.owen(params, x, bgs, lib[k], NP, rng)
        P = [p for p in pr[i] if p not in removed]
        FX[i] = masked_value(x, bgs, removed) if removed else fx(x); V0[i] = v_empty(bgs)
        DA[i] = FX[i] - masked_value(x, bgs, list(P) + list(removed))
    np.savez(f, PHI=PHI, keys=ks, FX=FX, V0=V0, DA=DA, probe_used=np.array([len(pr[i]) for i in range(n)]))
    print(tag, 'done', round(time.time() - t), 's', flush=True)

np.save(f'{OUT}/pairs.npy', np.array(PAIRS)); print('pairs (T,U):', PAIRS, flush=True)
compute(np.arange(52), [], 'full_a', 11)
compute(np.arange(52), [], 'full_b', 12)
for T, U in PAIRS:
    compute(np.array([s for s in range(52) if s != U]), [U], f'minus_{U}', 100 + U)
