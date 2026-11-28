"""Coherence when U is pruned from the original trees versus when every tree is rebuilt
(04/10), for low-importance and important removed sensors.
Output: results/coherence_pruned.json.   Paper: Table 6, Figure A.1.
"""
import numpy as np, json, importlib.util
spec = importlib.util.spec_from_file_location('ci', '13_analyze_coherence_important.py')
src = open('13_analyze_coherence_important.py').read().split("pairs = np.load")[0]
exec(src)                                   # defines comb, methods, A_, ka, B_, n, pr8
def paired(a, b):
    v = a - b; bs = v[np.random.RandomState(0).randint(0, len(v), (2000, len(v)))].mean(1)
    return dict(diff=round(float(v.mean()), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / 2000)))
out = {}
for tag, pfile, rebuilt_dir in [('low', '../results/coherence/pairs.npy', '../results/coherence'), ('important', '../results/coherence_important/pairs.npy', '../results/coherence_important')]:
    pairs = np.load(pfile); res = {}
    for mode, d_ in [('rebuilt', rebuilt_dir), ('pruned', '../results/coherence_pruned')]:
        pooled = {m: [] for m in A_}; noise = {m: [] for m in A_}; sw = []; per = {}
        for T, U in pairs:
            R_, kr = methods(f'{d_}/minus_{U}.npz', [U]); sw.append(float((kr != ka).mean())); row = {}
            for m in A_:
                rel = np.abs(A_[m][:, T] - R_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9); nz = np.abs(A_[m][:, T] - B_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9)
                pooled[m].append(rel); noise[m].append(nz); row[m] = round(float(np.median(rel)) * 100, 1)
            per[f'T{T + 1}/U{U + 1}'] = row
        ex = {m: (np.log(np.stack(pooled[m]) + 1e-6) - np.log(np.stack(noise[m]) + 1e-6)).mean(0) for m in pooled}
        res[mode] = dict(per_pair=per, switch=[round(s, 3) for s in sw],
                         pooled={m: dict(median=round(float(np.median(np.concatenate(pooled[m]))) * 100, 1), noise=round(float(np.median(np.concatenate(noise[m]))) * 100, 1)) for m in pooled},
                         excess_log_mean={m: round(float(ex[m].mean()), 3) for m in ex},
                         excess_log_vs_H0={m: paired(ex[m], ex['H0']) for m in ['naive', 'Selected', 'Ensemble']},
                         excess_log_H0_ci=paired(ex['H0'], np.zeros(n)))
        res[mode + '_ex'] = ex
    res['pruned_minus_rebuilt_excess'] = {m: paired(res['pruned_ex'][m], res['rebuilt_ex'][m]) for m in A_}
    del res['pruned_ex'], res['rebuilt_ex']; out[tag] = res
json.dump(out, open('../results/coherence_pruned.json', 'w'), indent=1); print(json.dumps(out, indent=1))
