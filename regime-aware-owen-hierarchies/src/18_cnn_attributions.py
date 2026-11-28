"""CNN detector (as 11_train_cnn_detector.py, loading its trained parameters) with all
attributions saved for the baseline and deletion-fidelity analyses.
Output: results/cnn_runs.npz, cnn_attribution_summary.json.   Paper: Table A.3.
"""
import numpy as np, jax, jax.numpy as jnp, optax, json, itertools, os, time
import detector as DET
import common as C
from common import d, split, NORMAL_POOL, Xlast, ward, regime_labels, random_labels, library, oracle_tree, A, tep_data
from scipy.stats import spearmanr
def init(k):
    k1, k2, k3 = jax.random.split(k, 3)
    return dict(W1=jax.random.normal(k1, (3, 52, 32)) * np.sqrt(2 / 156), b1=jnp.zeros(32),
                W2=jax.random.normal(k2, (3, 32, 32)) * np.sqrt(2 / 96), b2=jnp.zeros(32),
                W3=jax.random.normal(k3, (32, 1)) * 0.05, b3=jnp.zeros(1))
def conv(X, W, b):
    T = X.shape[1] - 2; return jax.nn.relu(sum(jnp.einsum('btd,dc->btc', X[:, k:k + T], W[k]) for k in range(3)) + b)
def logits(p, X, key=None):
    h = conv(conv(X, p['W1'], p['b1']), p['W2'], p['b2']).mean(1)
    if key is not None: h = h * jax.random.bernoulli(key, 0.8, h.shape) / 0.8
    return (h @ p['W3'] + p['b3'])[:, 0]
pred = jax.jit(logits)
f_cp = '../results/cnn_params.npz'
Xtr, ytr = d['Xtr'], d['ytr']
if os.path.exists(f_cp): cp = {k: jnp.asarray(v) for k, v in np.load(f_cp).items()}
else:
    key = jax.random.PRNGKey(1); cp = init(key); opt = optax.adam(1e-3); st = opt.init(cp); pw = (ytr == 0).sum() / (ytr == 1).sum()
    @jax.jit
    def upd(p, st, xb, yb, k):
        L = lambda p: jnp.mean(jnp.where(yb > 0, pw, 1.) * optax.sigmoid_binary_cross_entropy(logits(p, xb, k), yb))
        g = jax.grad(L)(p); u, st = opt.update(g, st); return optax.apply_updates(p, u), st
    rng = np.random.RandomState(1)
    for ep in range(8):
        for b in np.array_split(rng.permutation(len(Xtr)), len(Xtr) // 64):
            key, k = jax.random.split(key); cp, st = upd(cp, st, Xtr[b], ytr[b], k)
    np.savez(f_cp, **{k: np.asarray(v) for k, v in cp.items()})
DET.predict = lambda _p, X: pred(cp, X)            # route every model call to the CNN
z = np.asarray(pred(cp, jnp.asarray(d['Xte']))); thr = float(np.quantile(z[split['cal']], 0.99)); alarm = z > thr
perf = dict(FAR_heldout=float(alarm[split['te_norm']].mean()), **{f'DR_fault_{f}': float(alarm[d['fte'] == f].mean()) for f in tep_data.FAULTS})
rng = np.random.RandomState(2027); idx, fault = [], []
for f, nn in zip(tep_data.FAULTS, [10, 10, 10, 9, 9, 9, 9, 9]):
    c = np.where((d['fte'] == f) & alarm & split['test_mask'])[0]; idx += list(rng.choice(c, nn, replace=False)); fault += [f] * nn
idx += list(rng.choice(split['te_norm'], 25, replace=False)); fault += [0] * 25; idx, fault = np.array(idx), np.array(fault); n = len(idx)
F = np.arange(52); lab = regime_labels(4, 42); rlab = random_labels(lab, 4)
LIB = {'naive': A.FlatTree(F), 'H0': ward(Xlast, F)}; LIB.update(library(F, lab, 4, 'reg')); LIB.update(library(F, rlab, 4, 'rnd'))
ORA = {f: oracle_tree(f, F) for f in [0] + tep_data.FAULTS}; keys = ['naive', 'H0', 'oracle'] + [k for k in LIB if k[:3] in ('reg', 'rnd')]
probe = np.stack([np.random.RandomState(5000 + i).choice(52, 8, replace=False) for i in range(n)])
R = 10; PHI = np.zeros((R, n, len(keys), 52)); FX = np.zeros((R, n)); V0 = np.zeros((R, n)); DA = np.zeros((R, n)); BG = []
t = time.time()
for r in range(R):
    rr = np.random.RandomState(r); rows = rr.choice(len(NORMAL_POOL), (n, 4)); BG.append(rows)
    for i, j in enumerate(idx):
        x = d['Xte'][j]; bgs = NORMAL_POOL[rows[i]]
        for q, k in enumerate(keys): PHI[r, i, q] = A.owen(None, x, bgs, ORA[fault[i]] if k == 'oracle' else LIB[k], 8, rr)
        FX[r, i] = C.fx(x); V0[r, i] = C.v_empty(bgs); DA[r, i] = FX[r, i] - C.masked_value(x, bgs, probe[i])
    print('cnn run', r, round(time.time() - t), flush=True)
np.savez('../results/cnn_runs.npz', PHI=PHI, FX=FX, V0=V0, DA=DA, BG=np.array(BG), idx=idx, fault=fault, probe=probe, keys=keys, thr=thr)
B20 = NORMAL_POOL[np.random.RandomState(999).choice(len(NORMAL_POOL), 20, replace=False)]
IMP = np.array([[C.fx(d['Xte'][j]) - C.masked_value(d['Xte'][j], B20, [s]) for s in range(52)] for j in idx])
def combine(r, pre, tau=50.0):
    c_ = ['H0'] + [k for k in keys if k.startswith(pre)]; q = [keys.index(k) for k in c_]; P = PHI[r][:, q]
    dp = np.take_along_axis(P, probe[:, None, :].repeat(len(q), 1), 2).sum(2)
    c = -np.abs(DA[r][:, None] - dp) / (np.abs(FX[r] - V0[r])[:, None] + 1e-6); ks = c.argmax(1)
    w = np.exp(tau * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    return P[np.arange(n), ks], (w[:, :, None] * P).sum(1)
def aopc(x, bgs, phi):
    o = np.argsort(-phi)[:10]; Xs = []
    for k in range(1, 11):
        X = np.repeat(x[None], len(bgs), 0).copy(); X[:, :, o[:k]] = bgs[:, :, o[:k]]; Xs.append(X)
    return C.fx(x) - np.asarray(pred(cp, jnp.asarray(np.concatenate(Xs)))).mean()
per = {}
for r in range(R):
    M = {k: PHI[r][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M['Selected'], M['Ensemble'] = combine(r, 'reg'); M['Rnd-Selected'], M['Rnd-Ensemble'] = combine(r, 'rnd')
    for k, v in M.items(): per.setdefault(k, []).append(v)
S = {}
for k, v in per.items():
    fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[i])[0] for i in range(n)] for q in v], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in v]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
    dele = np.mean([[aopc(d['Xte'][idx[i]], NORMAL_POOL[BG[r][i]], v[r][i]) for i in range(n)] for r in range(5)], 0)
    S[k] = (fid, stab, dele)
def ci(v):
    bs = v[np.random.RandomState(0).randint(0, len(v), (2000, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bs
def paired(a, b):
    m, bs = ci(a - b); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=m[0], lo=m[1], hi=m[2], p=float(max(p, 1 / 2000)))
res = dict(perf=perf, n=int(n), table={k: dict(fid=ci(v[0])[0], stab=ci(v[1])[0], aopc=ci(v[2])[0]) for k, v in S.items()},
           paired={f'{a} - {b}': {m: paired(S[a][q], S[b][q]) for q, m in enumerate(['fid', 'stab', 'aopc'])}
                   for a, b in [('Ensemble', 'H0'), ('Selected', 'H0'), ('oracle', 'H0'), ('naive', 'H0'), ('Ensemble', 'Rnd-Ensemble'), ('Rnd-Ensemble', 'H0')]})
json.dump(res, open('../results/cnn_attribution_summary.json', 'w'), indent=1); print(json.dumps(res, indent=1))
