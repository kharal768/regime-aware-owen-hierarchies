"""Detector-training sensitivity: for the original LSTM (seed 0, runs 0-4) and each
retrained LSTM, paired AOPC differences (runs 0-4), rank fidelity and stability over 5 runs.
Output: results/retrain_results.json.   Paper: Table 7 (lower part).
"""
import numpy as np, json, glob, itertools, os
import jax.numpy as jnp
from scipy.stats import spearmanr
import detector
from common import d, NORMAL_POOL
import analysis_utils as V
def ci_paired(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=round(float(v.mean()), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(p, 1 / B)))
def scores(ph, IMP):
    n = len(IMP); fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[i])[0] for i in range(n)] for q in ph], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in ph]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
    return fid, stab
out = {}
P0 = np.load('../results/aopc_per_instance.npz')
for sd in sorted(glob.glob('../results/retrain/seed*')):
    if not os.path.exists(f'{sd}/aopc.npz'): continue
    s = sd.split('seed')[-1]; A = np.load(f'{sd}/aopc.npz'); m = np.load(f'{sd}/meta.npz'); fault = m['fault']; al = fault > 0
    p = detector.load(f'{sd}/detector.pkl'); pred = lambda X: detector.predict(p, X)
    runs = [np.load(f'{sd}/run_{r:02d}.npz', allow_pickle=True) for r in range(5)]; keys = list(runs[0]['keys'])
    rq = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('rnd')]
    ru = np.array([[V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], runs[r]['PHI'][i, rq].mean(0))[0] for i, j in enumerate(m['idx'])] for r in range(5)])
    a = {k: A[k].mean(0) for k in A.files}; a['Rnd-Uniform'] = ru.mean(0)
    gq = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('reg')]
    S = {k: scores(v, m['IMP']) for k, v in [('H0', [r['PHI'][:, keys.index('H0')] for r in runs]), ('Uniform', [r['PHI'][:, gq].mean(1) for r in runs]), ('naive', [r['PHI'][:, keys.index('naive')] for r in runs])]}
    out[f'seed{s}'] = dict(perf=json.load(open(f'{sd}/perf.json')), aopc={k: round(float(v.mean()), 3) for k, v in a.items()},
        paired={f'{x} - {y}': ci_paired(a[x] - a[y]) for x, y in [('Ensemble', 'H0'), ('Uniform', 'H0'), ('Own-cluster', 'H0'), ('oracle', 'H0'), ('Ensemble', 'Rnd-Ensemble'), ('Uniform', 'Rnd-Uniform'), ('Ensemble', 'Uniform'), ('naive', 'H0')]},
        paired_alarms={f'{x} - {y}': ci_paired(a[x][al] - a[y][al]) for x, y in [('Ensemble', 'H0'), ('Uniform', 'H0'), ('Uniform', 'Rnd-Uniform')]},
        rel_gain_pct={k: round(100 * (a[k].mean() - a['H0'].mean()) / a['H0'].mean(), 2) for k in ['Ensemble', 'Uniform', 'Own-cluster']},
        fid_stab={k: dict(fid=round(float(v[0].mean()), 3), stab=round(float(v[1].mean()), 3)) for k, v in S.items()},
        stab_paired_uniform_minus_H0=ci_paired(S['Uniform'][1] - S['H0'][1]))
    print(s, json.dumps(out[f'seed{s}']['paired']), flush=True)
json.dump(out, open('../results/retrain_results.json', 'w'), indent=1)
