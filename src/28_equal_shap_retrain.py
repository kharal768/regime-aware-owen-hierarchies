"""Equal-budget naive SHAP (40 antithetic pairs) on a retrained LSTM (seed given), runs 0-4
with the same backgrounds; AOPC and stability compared with the uniform regime average and
H0 (8 pairs). Usage: python 28_equal_shap_retrain.py <seed>
Output: results/equal_shap_retrain_seed<s>.json.   Paper: Section 6.5 (detector training).
"""
import numpy as np, json, sys, itertools
import jax.numpy as jnp
import detector, attribution as A
from common import d, NORMAL_POOL
import analysis_utils as V
s = sys.argv[1]; D_ = f'../results/retrain/seed{s}'
p = detector.load(f'{D_}/detector.pkl'); pred = lambda X: detector.predict(p, X)
A.detector = type('D', (), {'predict': staticmethod(lambda _p, X: pred(X))})
m = np.load(f'{D_}/meta.npz'); idx = m['idx']; n = len(idx)
runs = [np.load(f'{D_}/run_{r:02d}.npz', allow_pickle=True) for r in range(5)]; keys = list(runs[0]['keys'])
FL = A.FlatTree(np.arange(52)); gq = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('reg')]
SH = []
for r in range(5):
    rng = np.random.RandomState(6000 + r)
    SH.append(np.stack([A.owen(None, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], FL, 40, rng) for i, j in enumerate(idx)])); print('run', r, flush=True)
U = [r['PHI'][:, gq].mean(1) for r in runs]; H = [r['PHI'][:, keys.index('H0')] for r in runs]
ao = lambda P: np.mean([[V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], P[r][i])[0] for i, j in enumerate(idx)] for r in range(5)], 0)
def stab(P):
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in P]
    return np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
def ci(v):
    bs = v[np.random.RandomState(0).randint(0, n, (2000, n))].mean(1); pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=round(float(v.mean()), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(pv, 1 / 2000)))
aS, aU, aH = ao(SH), ao(U), ao(H); sS, sU, sH = stab(SH), stab(U), stab(H)
res = dict(seed=int(s), aopc=dict(SHAPx5=round(float(aS.mean()), 3), Uniform=round(float(aU.mean()), 3), H0=round(float(aH.mean()), 3)),
           stab=dict(SHAPx5=round(float(sS.mean()), 3), Uniform=round(float(sU.mean()), 3), H0=round(float(sH.mean()), 3)),
           aopc_SHAPx5_minus_Uniform=ci(aS - aU), stab_SHAPx5_minus_Uniform=ci(sS - sU))
json.dump(res, open(f'../results/equal_shap_retrain_seed{s}.json', 'w'), indent=1); print(json.dumps(res))
