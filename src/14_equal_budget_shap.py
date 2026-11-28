"""Equal-budget naive SHAP: unconstrained Shapley with 40 antithetic pairs (the ensemble's
5 x 8), runs 0-9, same backgrounds as the main runs.
Output: results/equal_shap/.   Paper: Table 4 (SHAP x5).
"""
import numpy as np, os, time
from common import *
I = np.load('../results/instances.npz'); idx = I['idx']; n = len(idx)
FL = A.FlatTree(np.arange(52)); os.makedirs('../results/equal_shap', exist_ok=True)
for r in range(10):
    f = f'../results/equal_shap/run_{r:02d}.npy'
    if os.path.exists(f): continue
    base = np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True); rng = np.random.RandomState(4000 + r); t = time.time()
    np.save(f, np.stack([A.owen(params, d['Xte'][j], NORMAL_POOL[base['bg_rows'][i]], FL, 40, rng) for i, j in enumerate(idx)]))
    print('eqshap run', r, round(time.time() - t), flush=True)
