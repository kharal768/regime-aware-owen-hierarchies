"""Analysis of the rebuilt-tree coherence experiment, the K sweep and the sampling-budget check.
Input:  results/coherence/, ksweep/, budget/.
Output: results/rest_results.json.   Paper: Table A.2, Section 6.5, Table 6 (rebuilt rows).
"""
import numpy as np, glob, json, itertools, os
from scipy.stats import spearmanr
I = np.load('../results/instances.npz'); idx, fault = I['idx'], I['fault']; n = len(idx)
IMP = np.load('../results/occlusion_importance.npy'); probes = np.load('../results/probes.npz')
res = {}
def ci(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bs
def paired(a, b):
    m, bs = ci(a - b); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=m[0], lo=m[1], hi=m[2], p=float(max(p, 1 / 2000)))
def comb(P, cands, pr, DA, FX, V0, tau=50.0):
    dp = np.array([[P[i, c, pr[i]].sum() for c in range(P.shape[1])] for i in range(len(P))])
    c = -np.abs(DA[:, None] - dp) / (np.abs(FX - V0)[:, None] + 1e-6); ks = c.argmax(1)
    w = np.exp(tau * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    return P[np.arange(len(P)), ks], (w[:, :, None] * P).sum(1), ks
def scores(ph, rows=None):
    rows = np.arange(n) if rows is None else rows
    fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[r])[0] for i, r in enumerate(rows)] for q in ph], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in ph]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(len(rows))])
    return fid, stab

# ---------- coherence ----------
C = '../results/coherence'
if os.path.exists(f'{C}/pairs.npy') and len(glob.glob(f'{C}/minus_*.npz')) == 5:
    pairs = np.load(f'{C}/pairs.npy'); pr8 = probes['m8']
    def methods(f, removed):
        z = np.load(f, allow_pickle=True); ks = list(z['keys']); P = z['PHI']
        regs = ['H0'] + [k for k in ks if k.startswith('reg')]; Q = P[:, [ks.index(k) for k in regs]]
        pr = [[q for q in pr8[i] if q not in removed] for i in range(n)]
        s, e, kk = comb(Q, regs, pr, z['DA'], z['FX'], z['V0'])
        return dict(naive=P[:, ks.index('naive')], H0=P[:, ks.index('H0')], Selected=s, Ensemble=e), kk
    A_, ka = methods(f'{C}/full_a.npz', []); B_, kb = methods(f'{C}/full_b.npz', [])
    out = {'pairs_T_U_(0-based sensor index)': pairs.tolist(), 'per_pair': {}}; pooled = {m: [] for m in A_}; noise = {m: [] for m in A_}
    switch = []
    for T, U in pairs:
        R_, kr = methods(f'{C}/minus_{U}.npz', [U]); switch.append(float((kr != ka).mean()))
        row = {}
        for m in A_:
            rel = np.abs(A_[m][:, T] - R_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9)
            nz = np.abs(A_[m][:, T] - B_[m][:, T]) / (np.abs(A_[m][:, T]) + 1e-9)
            pooled[m].append(rel); noise[m].append(nz)
            row[m] = dict(median=round(float(np.median(rel)) * 100, 1), noise_median=round(float(np.median(nz)) * 100, 1))
        out['per_pair'][f'T{T + 1}/U{U + 1}'] = row
    out['selection_switch_rate_when_U_removed'] = [round(s, 3) for s in switch]
    out['pooled'] = {m: dict(median=round(float(np.median(np.concatenate(pooled[m]))) * 100, 1),
                             noise_median=round(float(np.median(np.concatenate(noise[m]))) * 100, 1),
                             excess_median=round(float(np.median(np.concatenate(pooled[m])) - np.median(np.concatenate(noise[m]))) * 100, 1))
                     for m in pooled}
    # paired test on per-instance mean (over pairs) log-relative change vs H0
    L = {m: np.log(np.stack(pooled[m]) + 1e-6).mean(0) for m in pooled}
    out['paired_log_rel_vs_H0'] = {m: paired(L[m], L['H0']) for m in ['naive', 'Selected', 'Ensemble']}
    res['coherence'] = out

# ---------- K sweep ----------
KS = sorted(glob.glob('../results/ksweep/run_*.npz'))
if KS:
    out = {}
    runs = [np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True) for r in range(len(KS))]
    ks_runs = [np.load(f, allow_pickle=True) for f in KS]
    for K in [3, 4, 5, 6]:
        E, S_ = [], []
        for base, kz in zip(runs, ks_runs):
            bk = list(base['keys']); H0 = base['PHI'][:, bk.index('H0')]
            if K == 4: regs = [base['PHI'][:, bk.index(k)] for k in bk if k.startswith('reg')]
            else:
                kk = list(kz['keys']); regs = [kz['PHI'][:, kk.index(k)] for k in kk if k.startswith(f'K{K}_')]
            P = np.stack([H0] + regs, 1)
            s, e, _ = comb(P, None, probes['m8'], base['DA_m8'], base['FX'], base['V0']); E.append(e); S_.append(s)
        fe, se = scores(E); fs, ss = scores(S_)
        out[f'K={K}'] = dict(candidates=len(regs) + 1, ens_fid=ci(fe)[0], ens_stab=ci(se)[0], sel_fid=ci(fs)[0], sel_stab=ci(ss)[0])
    H = [r['PHI'][:, list(r['keys']).index('H0')] for r in runs]; fh, sh = scores(H)
    out['H0_same_runs'] = dict(fid=ci(fh)[0], stab=ci(sh)[0]); out['n_runs'] = len(KS)
    res['ksweep'] = out

# ---------- MC budget check ----------
BS = sorted(glob.glob('../results/budget/run_*.npz'))
if BS:
    bz = [np.load(f, allow_pickle=True) for f in BS]; sub = bz[0]['sub']; keys = list(bz[0]['keys'])
    base = [np.load(f'../results/runs/run_{r:02d}.npz', allow_pickle=True) for r in range(len(BS))]
    out = {}
    for label, src in [('8 pairs', [b['PHI'][sub] for b in base]), ('32 pairs', [b['PHI'] for b in bz])]:
        tab = {}
        for m in ['naive', 'H0', 'oracle']:
            f, s = scores([P[:, keys.index(m)] for P in src], sub); tab[m] = dict(fid=ci(f)[0], stab=ci(s)[0])
        for pre, nm in [('reg', 'Ensemble'), ('rnd', 'Rnd-Ensemble')]:
            E, S_ = [], []
            for P, b in zip(src, base):
                c = ['H0'] + [k for k in keys if k.startswith(pre)]; Q = P[:, [keys.index(k) for k in c]]
                s, e, _ = comb(Q, c, probes['m8'][sub], b['DA_m8'][sub], b['FX'][sub], b['V0'][sub]); E.append(e); S_.append(s)
            f, s = scores(E, sub); tab[nm] = dict(fid=ci(f)[0], stab=ci(s)[0])
            f, s = scores(S_, sub); tab[nm.replace('Ensemble', 'Selected')] = dict(fid=ci(f)[0], stab=ci(s)[0])
        out[label] = tab
    out['n_instances'] = int(len(sub)); out['n_runs'] = len(BS); res['budget_check'] = out
json.dump(res, open('../results/rest_results.json', 'w'), indent=1); print(json.dumps(res, indent=1))
