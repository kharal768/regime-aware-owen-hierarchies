"""Controls for the uniform average: uniform average of the random-partition library,
equal-budget naive SHAP (14), and equal-compute H0 (09), on rank fidelity, stability and
AOPC (runs 0-9).
Output: results/uniform_controls.json.   Paper: Table 4, Section 6.2.
"""
import numpy as np, json, importlib
from common import *
import analysis_utils as V
AN = importlib.import_module('03_analyze_main'); runs = AN.runs; keys = AN.keys; idx, fault = AN.idx, AN.fault; n = AN.n
pred = lambda X: detector.predict(params, X)
rq = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('rnd')]
gq = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('reg')]
M = {'Uniform': [r['PHI'][:, gq].mean(1) for r in runs], 'Rnd-Uniform': [r['PHI'][:, rq].mean(1) for r in runs],
     'Uniform-regimes-only': [r['PHI'][:, gq[1:]].mean(1) for r in runs]}
S = {k: AN.per_instance_scores(v[:10]) for k, v in M.items()}
S['H0x5'] = AN.per_instance_scores([np.load(f'../results/equal_compute/run_{r:02d}.npy') for r in range(10)])
S['SHAPx5'] = AN.per_instance_scores([np.load(f'../results/equal_shap/run_{r:02d}.npy') for r in range(10)])
S['H0'] = AN.per_instance_scores([r['PHI'][:, keys.index('H0')] for r in runs[:10]])
S['naive'] = AN.per_instance_scores([r['PHI'][:, keys.index('naive')] for r in runs[:10]])
S['Ensemble'] = AN.per_instance_scores([AN.method_phis(r)[0]['Ensemble'] for r in runs[:10]])
AO = {k: np.zeros((10, n)) for k in ['Rnd-Uniform', 'Uniform-regimes-only', 'SHAPx5', 'H0x5']}
for r in range(10):
    ph = {'Rnd-Uniform': M['Rnd-Uniform'][r], 'Uniform-regimes-only': M['Uniform-regimes-only'][r], 'SHAPx5': np.load(f'../results/equal_shap/run_{r:02d}.npy'), 'H0x5': np.load(f'../results/equal_compute/run_{r:02d}.npy')}
    for i, j in enumerate(idx):
        b = NORMAL_POOL[runs[r]['bg_rows'][i]]
        for k in AO: AO[k][r, i] = V.aopc_batch(pred, d['Xte'][j], b, ph[k][i])[0]
    print('run', r, flush=True)
P = np.load('../results/aopc_per_instance.npz'); ao = {k: v.mean(0) for k, v in AO.items()}
ao.update({k: P[f'run_{k}'] for k in ['H0', 'naive', 'Ensemble', 'Uniform', 'Rnd-Ensemble']})
h5 = json.load(open('../results/equal_compute_aopc.json'))
res = dict(note='runs 1-10 (0-9) for all entries; stability over 10 runs, so not comparable to the 20-run values in Table A.1',
           fid_stab={k: dict(fid=[round(x, 3) for x in AN.boot_ci(v[0])[:3]], stab=[round(x, 3) for x in AN.boot_ci(v[1])[:3]]) for k, v in S.items()},
           aopc={k: [round(x, 3) for x in AN.boot_ci(v)[:3]] for k, v in ao.items()},
           aopc_H0x5_from_17=h5['H0x5'][:3])
pairs = [('Uniform', 'Rnd-Uniform'), ('Uniform', 'SHAPx5'), ('Uniform', 'H0x5'), ('SHAPx5', 'naive'), ('Uniform', 'naive'), ('Ensemble', 'SHAPx5'), ('Uniform-regimes-only', 'Uniform')]
res['paired_fid_stab'] = {f'{a} - {b}': dict(fid=AN.paired(S[a][0], S[b][0]), stab=AN.paired(S[a][1], S[b][1])) for a, b in pairs}
res['paired_aopc'] = {f'{a} - {b}': AN.paired(ao[a], ao[b]) for a, b in pairs if a in ao and b in ao}
json.dump(res, open('../results/uniform_controls.json', 'w'), indent=1); print(json.dumps(res, indent=1))
