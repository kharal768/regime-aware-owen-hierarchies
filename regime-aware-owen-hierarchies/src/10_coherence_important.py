"""Coherence stress test with an important removed sensor: U is the highest-ranked unused
sensor in the other top-level branch of H0 (targets T at H0 ranks 1,3,5,7,9).
Reuses full_a/full_b from 04_coherence_rebuilt.py.
Output: results/coherence_important/.   Paper: Table 6, Figure A.1(b).
"""
import numpy as np, os, time
from common import *
from scipy.cluster.hierarchy import fcluster
NP = 16; K = 4
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
run0 = np.load('../results/runs/run_00.npz', allow_pickle=True); bg_rows = run0['bg_rows']
keys0 = list(run0['keys']); h0 = np.abs(run0['PHI'][:, keys0.index('H0')]).mean(0); rank = list(np.argsort(-h0))
c = np.nan_to_num(np.corrcoef(Xlast.T)); Dm = 1 - np.abs(c); np.fill_diagonal(Dm, 0)
from scipy.cluster.hierarchy import linkage; from scipy.spatial.distance import squareform
branch = fcluster(linkage(squareform(np.clip((Dm + Dm.T) / 2, 0, None), checks=False), 'ward'), 2, 'maxclust')
used = set(); PAIRS = []
for a in [0, 2, 4, 6, 8]:
    T = int(rank[a]); used.add(T)
    U = next(int(s) for s in rank if s not in used and s != T and branch[s] != branch[T]); used.add(U); PAIRS.append((T, U))
lab = regime_labels(K, 42); pr = np.load('../results/probes.npz')['m8']
OUT = '../results/coherence_important'; os.makedirs(OUT, exist_ok=True); np.save(f'{OUT}/pairs.npy', np.array(PAIRS))
print('pairs', PAIRS, 'U ranks', [rank.index(u) + 1 for _, u in PAIRS], flush=True)
for T, U in PAIRS:
    f = f'{OUT}/minus_{U}.npz'
    if os.path.exists(f): continue
    feats = np.array([s for s in range(52) if s != U]); rng = np.random.RandomState(100 + U); t = time.time()
    lib = {'naive': A.FlatTree(feats), 'H0': ward(Xlast, feats)}; lib.update(library(feats, lab, K, 'reg'))
    ks = list(lib); PHI = np.zeros((n, len(ks), 52)); FX = np.zeros(n); V0 = np.zeros(n); DA = np.zeros(n)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[bg_rows[i]]
        for q, k in enumerate(ks): PHI[i, q] = A.owen(params, x, bgs, lib[k], NP, rng)
        P = [p for p in pr[i] if p != U]; FX[i] = masked_value(x, bgs, [U]); V0[i] = v_empty(bgs)
        DA[i] = FX[i] - masked_value(x, bgs, P + [U])
    np.savez(f, PHI=PHI, keys=ks, FX=FX, V0=V0, DA=DA); print('minus', U, round(time.time() - t), flush=True)
