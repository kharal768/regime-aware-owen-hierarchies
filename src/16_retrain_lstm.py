"""Sensitivity to detector training: retrain the LSTM with seed s (same data, architecture,
8 epochs, threshold rule), draw 200 instances by the same rule (seed 2026), and repeat the
comparison over 5 runs with the same libraries. Usage: python 16_retrain_lstm.py <seed>
Output: results/retrain/seed<s>/.   Paper: Table 7 (lower part), Section 6.5.
"""
import numpy as np, os, sys, time, json
import tep_data, detector, attribution as A
import jax.numpy as jnp
import common as C
from common import d, NORMAL_POOL, Xlast, ward, regime_labels, random_labels, library, oracle_tree
import analysis_utils as V
s = int(sys.argv[1]); OUT = f'../results/retrain/seed{s}'; os.makedirs(OUT, exist_ok=True)
sp = np.load('../results/split.npz')
fp = f'{OUT}/detector.pkl'
if os.path.exists(fp): p = detector.load(fp)
else: p = detector.train(d['Xtr'], d['ytr'], epochs=8, lr=1e-3, seed=s); detector.save(p, fp)
pred = lambda X: detector.predict(p, X)
z = np.asarray(pred(jnp.asarray(d['Xte']))); thr = float(np.quantile(z[sp['cal']], 0.99)); alarm = z > thr
perf = dict(FAR=float(alarm[sp['te_norm']].mean()), **{f'DR_{f}': float(alarm[d['fte'] == f].mean()) for f in tep_data.FAULTS})
rng = np.random.RandomState(2026); idx, fault = [], []
for f, nn in zip(tep_data.FAULTS, [19] * 6 + [18] * 2):
    c = np.where((d['fte'] == f) & alarm & sp['test_mask'])[0]; idx += list(rng.choice(c, nn, replace=False)); fault += [f] * nn
idx += list(rng.choice(sp['te_norm'], 50, replace=False)); fault += [0] * 50; idx, fault = np.array(idx), np.array(fault); n = len(idx)
F = np.arange(52); lab = regime_labels(4, 42); rlab = random_labels(lab, 4)
LIB = {'naive': A.FlatTree(F), 'H0': ward(Xlast, F)}; LIB.update(library(F, lab, 4, 'reg')); LIB.update(library(F, rlab, 4, 'rnd'))
ORA = {f: oracle_tree(f, F) for f in [0] + tep_data.FAULTS}
keys = ['naive', 'H0', 'oracle'] + [k for k in LIB if k[:3] in ('reg', 'rnd')]
probe = np.stack([np.random.RandomState(1000 + i).choice(52, 8, replace=False) for i in range(n)])
from sklearn.cluster import KMeans
km = KMeans(4, random_state=42, n_init=10).fit(Xlast); own = km.predict(d['Xte'][idx][:, -1, :].astype(np.float64))
fx = lambda x: float(np.asarray(pred(jnp.asarray(x[None])))[0])
def mval(x, bgs, fs):
    X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, fs] = bgs[:, :, fs]; return float(np.asarray(pred(jnp.asarray(X))).mean())
A.detector = type('D', (), {'predict': staticmethod(lambda _p, X: pred(X))})
R = 5; res_runs = []
for r in range(R):
    f = f'{OUT}/run_{r:02d}.npz'
    if os.path.exists(f): continue
    t = time.time(); rr = np.random.RandomState(r); rows = rr.choice(len(NORMAL_POOL), (n, 4))
    PHI = np.zeros((n, len(keys), 52)); FX = np.zeros(n); V0 = np.zeros(n); DA = np.zeros(n)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[rows[i]]
        for q, k in enumerate(keys): PHI[i, q] = A.owen(None, x, bgs, ORA[fault[i]] if k == 'oracle' else LIB[k], 8, rr)
        FX[i] = fx(x); V0[i] = float(np.asarray(pred(jnp.asarray(bgs))).mean()); DA[i] = FX[i] - mval(x, bgs, probe[i])
    np.savez(f, PHI=PHI, keys=keys, FX=FX, V0=V0, DA=DA, bg_rows=rows); print('seed', s, 'run', r, round(time.time() - t), flush=True)
B20 = NORMAL_POOL[np.random.RandomState(999).choice(len(NORMAL_POOL), 20, replace=False)]
IMP = np.array([[fx(d['Xte'][j]) - mval(d['Xte'][j], B20, [q]) for q in range(52)] for j in idx])
np.savez(f'{OUT}/meta.npz', idx=idx, fault=fault, own=own, probe=probe, IMP=IMP, thr=thr)
json.dump(perf, open(f'{OUT}/perf.json', 'w'), indent=1)
# AOPC for all methods, runs 0-4, run backgrounds
runs = [np.load(f'{OUT}/run_{r:02d}.npz', allow_pickle=True) for r in range(R)]
def combo(run, pre, tau):
    cand = ['H0'] + [k for k in keys if k.startswith(pre)]; q = [keys.index(k) for k in cand]; P = run['PHI'][:, q]
    dp = np.take_along_axis(P, probe[:, None, :].repeat(len(q), 1), 2).sum(2)
    c = -np.abs(run['DA'][:, None] - dp) / (np.abs(run['FX'] - run['V0'])[:, None] + 1e-6)
    return P, V.ens_weights(c, tau), c
AO = {}
for r, run in enumerate(runs):
    P, w, c = combo(run, 'reg', 50.0); Pr, wr, _ = combo(run, 'rnd', 50.0)
    M = {k: run['PHI'][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M['Selected'] = P[np.arange(n), c.argmax(1)]; M['Ensemble'] = (w[:, :, None] * P).sum(1)
    M['Uniform'] = P.mean(1); M['Rnd-Ensemble'] = (wr[:, :, None] * Pr).sum(1)
    M['Own-cluster'] = run['PHI'][np.arange(n), [keys.index(f'reg{o}') for o in own]]
    for m, ph in M.items():
        AO.setdefault(m, np.zeros((R, n)))[r] = [V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[run['bg_rows'][i]], ph[i])[0] for i, j in enumerate(idx)]
    print('aopc run', r, flush=True)
np.savez(f'{OUT}/aopc.npz', **AO)
