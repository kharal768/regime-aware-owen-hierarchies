"""Case study: mean standardised deviation of each TEP variable over the alarm windows,
in standard deviations of the normal training run.
Output: results/case_deviations.json.   Paper: Section 6.6.
"""
import numpy as np, json, tep_data
d0 = tep_data._load('d00.dat'); mu, sd = d0.mean(0), d0.std(0)
names = [f'XMEAS({i})' for i in range(1, 42)] + [f'XMV({i})' for i in range(1, 12)]
out = {}
for f, a, b in [(6, 794, 804), (2, 313, 323), (4, 231, 241)]:     # windows of case alarms 60, 35, 44
    z = ((tep_data._load(f'd{f:02d}_te.dat') - mu) / sd)[a:b].mean(0)
    out[f'fault{f}'] = {names[i]: round(float(z[i]), 1) for i in np.argsort(-np.abs(z))}
json.dump(out, open('../results/case_deviations.json', 'w'), indent=1); print({k: list(v.items())[:6] for k, v in out.items()})
