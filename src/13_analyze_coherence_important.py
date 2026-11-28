"""Analysis of the important-sensor coherence experiment; its set-up code is also reused
by 25_analyze_coherence_pruned.py.
Output: results/coherence_important.json.   Paper: Table 6 (rebuilt, important U).
"""
import numpy as np, json
I = np.load('../results/instances.npz'); n = len(I['idx']); pr8 = np.load('../results/probes.npz')['m8']
C0 = '../results/coherence'; C1 = '../results/coherence_important'
def comb(P, pr, DA, FX, V0, tau=50.0):
    dp = np.array([[P[i, c, pr[i]].sum() for c in range(P.shape[1])] for i in range(len(P))])
    c = -np.abs(DA[:, None] - dp) / (np.abs(FX - V0)[:, None] + 1e-6); ks = c.argmax(1)
    w = np.exp(tau * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    return P[np.arange(len(P)), ks], (w[:, :, None] * P).sum(1), ks
def methods(f, removed):
    z = np.load(f, allow_pickle=True); ks = list(z['keys']); P = z['PHI']
    regs = ['H0'] + [k for k in ks if k.startswith('reg')]; Q = P[:, [ks.index(k) for k in regs]]
    s, e, kk = comb(Q, [[q for q in pr8[i] if q not in removed] for i in range(n)], z['DA'], z['FX'], z['V0'])
    return dict(naive=P[:, ks.index('naive')], H0=P[:, ks.index('H0')], Selected=s, Ensemble=e), kk
A_, ka = methods(f'{C0}/full_a.npz', []); B_, _ = methods(f'{C0}/full_b.npz', [])
pairs = np.load(f'{C1}/pairs.npy'); out = {'pairs_1based': [[int(t) + 1, int(u) + 1] for t, u in pairs], 'per_pair': {}}
pooled = {m: [] for m in A_}; noise = {m: [] for m in A_}; sw = []
for T, U in pairs:
    R_, kr = methods(f'{C1}/minus_{U}.npz', [U]); sw.append(float((kr != ka).mean())); row = {}
    for m in A_:
        rel = np.abs(A_[m][:, T] - R_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9); nz = np.abs(A_[m][:, T] - B_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9)
        pooled[m].append(rel); noise[m].append(nz); row[m] = dict(median=round(float(np.median(rel)) * 100, 1), noise_median=round(float(np.median(nz)) * 100, 1))
    out['per_pair'][f'T{T + 1}/U{U + 1}'] = row
out['switch'] = [round(s, 3) for s in sw]
out['pooled'] = {m: dict(median=round(float(np.median(np.concatenate(pooled[m]))) * 100, 1), noise_median=round(float(np.median(np.concatenate(noise[m]))) * 100, 1)) for m in pooled}
# paired test of excess over noise vs H0 (per instance, mean over pairs of log ratio of change to noise)
ex = {m: (np.log(np.stack(pooled[m]) + 1e-6) - np.log(np.stack(noise[m]) + 1e-6)).mean(0) for m in pooled}
def paired(a, b):
    v = a - b; bs = v[np.random.RandomState(0).randint(0, len(v), (2000, len(v)))].mean(1)
    return dict(diff=round(float(v.mean()), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(2 * min((bs <= 0).mean(), (bs >= 0).mean()), 1 / 2000)))
out['excess_log_vs_H0'] = {m: paired(ex[m], ex['H0']) for m in ['naive', 'Selected', 'Ensemble']}
out['excess_log_mean'] = {m: round(float(ex[m].mean()), 3) for m in ex}
json.dump(out, open('../results/coherence_important.json', 'w'), indent=1); print(json.dumps(out, indent=1))
