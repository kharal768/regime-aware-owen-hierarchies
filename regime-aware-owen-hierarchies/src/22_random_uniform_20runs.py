"""Uniform average of the random-partition library over all 20 runs: rank fidelity and
stability, and paired comparisons with the regime uniform average, the oracle and H0.
Output: results/random_uniform_20runs.json.   Paper: Table A.1, Figure 2, Section 6.2.
"""
import numpy as np, json, importlib
AN = importlib.import_module('03_analyze_main'); runs, keys = AN.runs, AN.keys
g = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('reg')]
q = [keys.index('H0')] + [keys.index(k) for k in keys if k.startswith('rnd')]
S = {'rndU': AN.per_instance_scores([r['PHI'][:, q].mean(1) for r in runs]),
     'U': AN.per_instance_scores([r['PHI'][:, g].mean(1) for r in runs]),
     'H0': AN.per_instance_scores([r['PHI'][:, keys.index('H0')] for r in runs]),
     'oracle': AN.per_instance_scores([r['PHI'][:, keys.index('oracle')] for r in runs])}
pp = lambda a, b: dict(fid=AN.paired(S[a][0], S[b][0]), stab=AN.paired(S[a][1], S[b][1]))
res = dict(rndU=dict(fid=list(AN.boot_ci(S['rndU'][0])[:3]), stab=list(AN.boot_ci(S['rndU'][1])[:3])),
           U_minus_rndU=pp('U', 'rndU'), oracle_minus_H0=pp('oracle', 'H0'), rndU_minus_H0=pp('rndU', 'H0'))
json.dump(res, open('../results/random_uniform_20runs.json', 'w'), indent=1); print(json.dumps(res, indent=1))
