"""Main analysis of the 20 stability runs (also imported as a module by later scripts).

Rank fidelity, stability, paired tests, selection-by-fault test, and the probe-size m /
temperature tau sweep; defines the shared helpers per_instance_scores, boot_ci, paired.
Input:  results/runs/, instances.npz, probes.npz.
Output: results/main_results.json, occlusion_importance.npy, per_instance_scores.npz.
Paper:  Table A.1 (rank fidelity, stability), Table 3, Figure 4(b).
"""
import numpy as np, glob, json, itertools, os
from scipy.stats import spearmanr, chi2_contingency
from common import *
R = sorted(glob.glob('../results/runs/run_*.npz'))
runs = [np.load(f, allow_pickle=True) for f in R]
keys = list(runs[0]['keys']); I = np.load('../results/instances.npz'); idx, fault = I['idx'], I['fault']
probes = np.load('../results/probes.npz'); n = len(idx)
print('runs:', len(runs))

# ---- reference importance (per-instance occlusion with 20 normal windows) ----
ref_f = '../results/occlusion_importance.npy'
if not os.path.exists(ref_f):
    rng = np.random.RandomState(999); B = NORMAL_POOL[rng.choice(len(NORMAL_POOL), 20, replace=False)]
    IMP = np.zeros((n, 52))
    for i, j in enumerate(idx):
        x = d['Xte'][j]; f0 = fx(x)
        for s in range(52): IMP[i, s] = f0 - masked_value(x, B, [s])
    np.save(ref_f, IMP)
IMP = np.load(ref_f)

def combine(run, prefix, m=8, tau=50.0):
    """Selected / ensemble attribution from H0 + candidates with given prefix."""
    cand = ['H0'] + [k for k in keys if k.startswith(prefix)]
    q = [keys.index(k) for k in cand]; P = run['PHI'][:, q]              # (n, C, 52)
    pr = probes[f'm{m}']; dp = np.take_along_axis(P, pr[:, None, :].repeat(len(q), 1), 2).sum(2)
    scale = np.abs(run['FX'] - run['V0']) + 1e-6
    c = -np.abs(run[f'DA_m{m}'][:, None] - dp) / scale[:, None]
    ks = c.argmax(1); sel = P[np.arange(n), ks]
    if np.isinf(tau): w = np.eye(len(q))[ks]
    else:
        w = np.exp(tau * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    ens = (w[:, :, None] * P).sum(1)
    return sel, ens, ks, cand

def method_phis(run, m=8, tau=50.0):
    M = {k: run['PHI'][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M['Selected'], M['Ensemble'], ks, cand = combine(run, 'reg', m, tau)
    M['Rnd-Selected'], M['Rnd-Ensemble'], _, _ = combine(run, 'rnd', m, tau)
    return M, ks, cand

def per_instance_scores(phis_by_run):
    """phis_by_run: list over runs of (n,52). -> fidelity (n,), stability (n,)"""
    fid = np.mean([[spearmanr(p[i], IMP[i])[0] for i in range(n)] for p in phis_by_run], 0)
    top = [np.argsort(-np.abs(p), 1)[:, :10] for p in phis_by_run]
    stab = np.zeros(n)
    for i in range(n):
        S = [set(t[i]) for t in top]
        stab[i] = np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(S, 2)])
    return np.nan_to_num(fid), stab

def boot_ci(v, B=2000, seed=0):
    rng = np.random.RandomState(seed); bs = v[rng.randint(0, len(v), (B, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), bs

def paired(a, b):
    m, lo, hi, bs = boot_ci(a - b); p = 2 * min((bs <= 0).mean(), (bs >= 0).mean())
    return dict(diff=round(m, 3), lo=round(lo, 3), hi=round(hi, 3), p=float(max(p, 1 / 2000)))

def evaluate(m=8, tau=50.0):
    per = {}
    for r in runs:
        M, _, _ = method_phis(r, m, tau)
        for k, v in M.items(): per.setdefault(k, []).append(v)
    return {k: per_instance_scores(v) for k, v in per.items()}

if __name__ == '__main__':
    res = {}
    S = evaluate()
    tab = {}
    for k, (fi, st) in S.items():
        a = boot_ci(fi); b = boot_ci(st)
        tab[k] = dict(fid=[round(x, 3) for x in a[:3]], stab=[round(x, 3) for x in b[:3]])
    res['table1'] = tab
    res['by_group'] = {g: {k: dict(fid=round(float(v[0][m].mean()), 3), stab=round(float(v[1][m].mean()), 3))
                           for k, v in S.items()} for g, m in [('alarms', fault > 0), ('normal', fault == 0)]}
    comps = [('Ensemble', 'H0'), ('Selected', 'H0'), ('Ensemble', 'oracle'), ('Selected', 'oracle'),
             ('Ensemble', 'naive'), ('Ensemble', 'Selected'), ('Ensemble', 'Rnd-Ensemble'),
             ('Rnd-Ensemble', 'H0')]
    res['paired'] = {f'{a} - {b}': dict(fid=paired(S[a][0], S[b][0]), stab=paired(S[a][1], S[b][1]))
                     for a, b in comps}
    np.savez('../results/per_instance_scores.npz', **{f'{k}_fid': v[0] for k, v in S.items()},
             **{f'{k}_stab': v[1] for k, v in S.items()})
    # ---- selection frequencies (primary run 0) + permutation test ----
    _, ks, cand = method_phis(runs[0])
    faults = sorted(set(fault)); T = np.array([[np.sum((fault == f) & (ks == c)) for c in range(len(cand))] for f in faults])
    chi, p_asym, dof, exp = chi2_contingency(T)
    rng = np.random.RandomState(0); cnt = 0; NP = 20000
    for _ in range(NP):
        fp = rng.permutation(fault)
        Tp = np.array([[np.sum((fp == f) & (ks == c)) for c in range(len(cand))] for f in faults])
        cnt += chi2_contingency(Tp)[0] >= chi
    res['selection'] = dict(candidates=cand, overall=np.bincount(ks, minlength=len(cand)).tolist(),
                            by_fault={int(f): T[q].tolist() for q, f in enumerate(faults)},
                            chi2=round(float(chi), 1), dof=int(dof), p_asymptotic=float(p_asym),
                            cells_expected_lt5=int((exp < 5).sum()), cells=int(exp.size),
                            perm_exceed=int(cnt), perm_n=NP, p_perm=(cnt + 1) / (NP + 1))
    # selection agreement across runs
    K_all = np.stack([method_phis(r)[1] for r in runs])
    res['selection']['agreement_with_run0'] = float((K_all == K_all[0]).mean())
    # ---- probe size m and temperature tau sweep for the ensemble ----
    sweep = {}
    for m in [4, 8, 12, 16]:
        for tau in [1.0, 10.0, 50.0, 200.0, np.inf]:
            Sx = evaluate(m, tau)
            sweep[f'm={m},tau={tau}'] = dict(ens_fid=round(float(Sx['Ensemble'][0].mean()), 3),
                                             ens_stab=round(float(Sx['Ensemble'][1].mean()), 3),
                                             sel_fid=round(float(Sx['Selected'][0].mean()), 3),
                                             sel_stab=round(float(Sx['Selected'][1].mean()), 3))
    res['exp5_sweep'] = sweep
    res['n_runs'] = len(runs)
    json.dump(res, open('../results/main_results.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ['table1', 'paired']}, indent=1))
    print(json.dumps({k: v for k, v in res['selection'].items() if k != 'by_fault'}))
