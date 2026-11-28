"""Equal-compute baseline: H0 with five times the sampling budget (40 antithetic pairs),
the same number of coalition evaluations as the five-candidate ensemble. Runs 0-9.
Output: results/equal_compute/, equal_compute.json.   Paper: Table 4 (H0 x5).
"""
import numpy as np, os, time, json, importlib, itertools
from common import *
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
H0 = ward(Xlast, np.arange(52)); os.makedirs('../results/equal_compute', exist_ok=True)
for r in range(10):
    f = f'../results/equal_compute/run_{r:02d}.npy'
    if os.path.exists(f): continue
    base = np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True); rng = np.random.RandomState(3000 + r); t = time.time()
    np.save(f, np.stack([A.owen(params, d['Xte'][j], NORMAL_POOL[base['bg_rows'][i]], H0, 40, rng) for i, j in enumerate(idx)]))
    print('eq run', r, round(time.time() - t), flush=True)
AN = importlib.import_module('03_analyze_main')
E, H = [], []
for r in range(10):
    M, _, _ = AN.method_phis(AN.runs[r]); E.append(M['Ensemble']); H.append(M['H0'])
H5 = [np.load(f'../results/equal_compute/run_{r:02d}.npy') for r in range(10)]
S = {k: AN.per_instance_scores(v) for k, v in [('H0 (8 pairs)', H), ('Ensemble (5 x 8 pairs)', E), ('H0 (40 pairs, equal compute)', H5)]}
res = {k: dict(fid=AN.boot_ci(v[0])[:3], stab=AN.boot_ci(v[1])[:3]) for k, v in S.items()}
res['paired: H0x5 - Ensemble'] = dict(fid=AN.paired(S['H0 (40 pairs, equal compute)'][0], S['Ensemble (5 x 8 pairs)'][0]),
                                      stab=AN.paired(S['H0 (40 pairs, equal compute)'][1], S['Ensemble (5 x 8 pairs)'][1]))
json.dump(res, open('../results/equal_compute.json', 'w'), indent=1); print(json.dumps(res, indent=1))
