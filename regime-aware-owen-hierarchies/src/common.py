"""Shared set-up for the TEP scripts: data, trained detector, explained instances, normal
background pool and the hierarchy libraries (H0, regimes, random partitions).
"""
import numpy as np, jax.numpy as jnp
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
import tep_data, detector, attribution as A

N_MIN = 50
d = tep_data.load()
params = detector.load('../results/detector.pkl')
split = np.load('../results/split.npz')
NORMAL_POOL = d['Xtr'][d['ytr'] == 0]                # 491 normal training windows
Xlast = d['Xtr'][:, -1, :].astype(np.float64)

def ward(X, feats):
    c = np.nan_to_num(np.corrcoef(X[:, feats].T), nan=0.0)
    D = 1 - np.abs(c); np.fill_diagonal(D, 0); D = np.clip((D + D.T) / 2, 0, None)
    return A.Tree(linkage(squareform(D, checks=False), 'ward'), feats)

def regime_labels(K=4, seed=42):
    return KMeans(K, random_state=seed, n_init=10).fit_predict(Xlast)

def library(feats, labels, K, prefix='reg'):
    lib = {}
    for k in range(K):
        m = labels == k
        if m.sum() >= N_MIN: lib[f'{prefix}{k}'] = ward(Xlast[m], feats)
    return lib

def random_labels(labels, K, seed=7):
    rng = np.random.RandomState(seed); perm = rng.permutation(len(labels))
    out = np.empty(len(labels), int); start = 0
    for k in range(K):
        n = (labels == k).sum(); out[perm[start:start + n]] = k; start += n
    return out

def oracle_tree(fault, feats):
    return ward(Xlast[d['ftr'] == fault], feats)

def instances(seed=2026):
    """150 alarms stratified over 8 faults (test set) + 50 held-out normal windows."""
    rng = np.random.RandomState(seed)
    z = np.asarray(detector.predict(params, jnp.asarray(d['Xte'])))
    alarm = z > float(split['thr'])
    per = [19] * 6 + [18] * 2; idx, fault = [], []
    for f, n in zip(tep_data.FAULTS, per):
        cand = np.where((d['fte'] == f) & alarm & split['test_mask'])[0]
        pick = rng.choice(cand, n, replace=False); idx += list(pick); fault += [f] * n
    pick = rng.choice(split['te_norm'], 50, replace=False); idx += list(pick); fault += [0] * 50
    return np.array(idx), np.array(fault)

def v_empty(bgs):
    return float(np.asarray(detector.predict(params, jnp.asarray(bgs))).mean())

def masked_value(x, bgs, feats_to_bg):
    """mean_b f(x with feats_to_bg replaced by b)."""
    X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, feats_to_bg] = bgs[:, :, feats_to_bg]
    return float(np.asarray(detector.predict(params, jnp.asarray(X))).mean())

def fx(x): return float(np.asarray(detector.predict(params, jnp.asarray(x[None])))[0])
