"""CNN detector: own-cluster and uniform baselines, AOPC (runs 0-4), matched candidate
similarity and probe diagnostics, from the attributions saved by 18_cnn_attributions.py.
Output: results/cnn_analysis.json.   Paper: Table A.3, Figure 3(b).
"""
import numpy as np, json, itertools, jax, jax.numpy as jnp
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
import common as C
from common import d, NORMAL_POOL, Xlast, regime_labels
import analysis_utils as V
import importlib.util, sys
cp = {k: jnp.asarray(v) for k, v in np.load('../results/cnn_params.npz').items()}
def conv(X, W, b):
    T = X.shape[1] - 2; return jax.nn.relu(sum(jnp.einsum('btd,dc->btc', X[:, k:k + T], W[k]) for k in range(3)) + b)
pred = jax.jit(lambda X: (conv(conv(X, cp['W1'], cp['b1']), cp['W2'], cp['b2']).mean(1) @ cp['W3'] + cp['b3'])[:, 0])
R0 = np.load('../results/cnn_runs.npz', allow_pickle=True)
PHI, FX, V0, DA, BG, idx, fault, probe, keys = [R0[k] for k in ['PHI', 'FX', 'V0', 'DA', 'BG', 'idx', 'fault', 'probe', 'keys']]; keys = list(keys); n = len(idx)
km = KMeans(4, random_state=42, n_init=10).fit(Xlast); assert (km.labels_ == regime_labels(4, 42)).all()
own = km.predict(d['Xte'][idx][:, -1, :].astype(np.float64))
def combine(r, pre, tau=50.0):
    c_ = ['H0'] + [k for k in keys if k.startswith(pre)]; q = [keys.index(k) for k in c_]; P = PHI[r][:, q]
    dp = np.take_along_axis(P, probe[:, None, :].repeat(len(q), 1), 2).sum(2)
    c = -np.abs(DA[r][:, None] - dp) / (np.abs(FX[r] - V0[r])[:, None] + 1e-6)
    return P, c
MS = ['naive', 'H0', 'oracle', 'Ensemble', 'Uniform', 'Own-cluster', 'Rnd-Ensemble', 'Rnd-Uniform']
AO = {m: np.zeros((5, n)) for m in MS}; CK, CA = [], []
for r in range(5):
    P, c = combine(r, 'reg'); Pr, cr = combine(r, 'rnd')
    M = {k: PHI[r][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M['Ensemble'] = (V.ens_weights(c, 50.)[:, :, None] * P).sum(1); M['Uniform'] = P.mean(1)
    M['Rnd-Ensemble'] = (V.ens_weights(cr, 50.)[:, :, None] * Pr).sum(1); M['Rnd-Uniform'] = Pr.mean(1)
    M['Own-cluster'] = PHI[r][np.arange(n), [keys.index(f'reg{o}') for o in own]]
    ca = np.zeros((n, P.shape[1]))
    for i, j in enumerate(idx):
        x = d['Xte'][j]; b = NORMAL_POOL[BG[r][i]]
        for m in MS: AO[m][r, i] = V.aopc_batch(pred, x, b, M[m][i])[0]
        for q in range(P.shape[1]): ca[i, q] = V.aopc_batch(pred, x, b, P[i, q])[0]
    CK.append(c); CA.append(ca); print('cnn aopc run', r, flush=True)
ao = {m: v.mean(0) for m, v in AO.items()}
old = json.load(open('../results/cnn_results.json'))['table']
def ci(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bs
def paired(a, b):
    m, bs = ci(a - b); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=m[0], lo=m[1], hi=m[2], p=float(max(p, 1 / 2000)))
CK, CA = np.stack(CK), np.stack(CA); rho = np.array([[spearmanr(CK[r, i], CA[r, i])[0] for i in range(n)] for r in range(5)])
H0q = keys.index('H0'); regs = [keys.index(k) for k in keys if k.startswith('reg')]; rnds = [keys.index(k) for k in keys if k.startswith('rnd')]
al = fault > 0
def sim(a, b): return np.array([spearmanr(a[i], b[i])[0] for i in range(n)])
ms = dict(H0_vs_H0_across=np.mean([sim(PHI[r][:, H0q], PHI[r + 1][:, H0q]) for r in range(0, 10, 2)], 0),
          H0_vs_reg_across=np.mean([np.mean([sim(PHI[r][:, H0q], PHI[r + 1][:, q]) for q in regs], 0) for r in range(0, 10, 2)], 0),
          H0_vs_rnd_across=np.mean([np.mean([sim(PHI[r][:, H0q], PHI[r + 1][:, q]) for q in rnds], 0) for r in range(0, 10, 2)], 0),
          H0_vs_reg_same=np.mean([np.mean([sim(PHI[r][:, H0q], PHI[r][:, q]) for q in regs], 0) for r in range(0, 10, 2)], 0))
# fidelity/stability for uniform & own-cluster (10 runs)
B20 = NORMAL_POOL[np.random.RandomState(999).choice(len(NORMAL_POOL), 20, replace=False)]
fxc = lambda x: float(np.asarray(pred(jnp.asarray(x[None])))[0])
def mv(x, fs):
    X = np.repeat(x[None], 20, 0).copy(); X[:, :, fs] = B20[:, :, fs]; return float(np.asarray(pred(jnp.asarray(X))).mean())
IMP = np.array([[fxc(d['Xte'][j]) - mv(d['Xte'][j], [s]) for s in range(52)] for j in idx])
def scores(ph):
    fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[i])[0] for i in range(n)] for q in ph], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in ph]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
    return fid, stab
U = [combine(r, 'reg')[0].mean(1) for r in range(10)]; OC = [PHI[r][np.arange(n), [keys.index(f'reg{o}') for o in own]] for r in range(10)]
Hh = [PHI[r][:, H0q] for r in range(10)]
SU, SO, SH = scores(U), scores(OC), scores(Hh)
res = dict(aopc={m: ci(v)[0] for m, v in ao.items()}, aopc_matches_paper={m: [old[m]['aopc'][0], round(float(ao[m].mean()), 3)] for m in ['naive', 'H0', 'oracle', 'Ensemble', 'Rnd-Ensemble'] if m in old},
           paired_aopc={f'{a} - {b}': paired(ao[a], ao[b]) for a, b in [('Ensemble', 'H0'), ('Uniform', 'H0'), ('Own-cluster', 'H0'), ('Uniform', 'Rnd-Uniform'), ('Ensemble', 'Uniform'), ('naive', 'H0')]},
           rel_gain_pct={m: round(100 * (ao[m].mean() - ao['H0'].mean()) / ao['H0'].mean(), 2) for m in ['Ensemble', 'Uniform', 'Own-cluster']},
           fid_stab=dict(Uniform=dict(fid=ci(SU[0])[0], stab=ci(SU[1])[0]), Own=dict(fid=ci(SO[0])[0], stab=ci(SO[1])[0]), H0=dict(fid=ci(SH[0])[0], stab=ci(SH[1])[0])),
           paired_stab=dict(Uniform_minus_H0=paired(SU[1], SH[1]), Own_minus_H0=paired(SO[1], SH[1])),
           probe_diag=dict(rho=round(float(np.nanmean(rho)), 3), picks_best=round(float((CK.argmax(2) == CA.argmax(2)).mean()), 3), chance=round(1 / CK.shape[2], 3)),
           matched_similarity={k: dict(alarms=round(float(v[al].mean()), 3), normal=round(float(v[~al].mean()), 3)) for k, v in ms.items()})
json.dump(res, open('../results/cnn_analysis.json', 'w'), indent=1); print(json.dumps(res, indent=1))
