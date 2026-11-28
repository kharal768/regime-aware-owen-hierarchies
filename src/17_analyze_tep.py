"""Extended analysis of the TEP/LSTM runs: own-cluster baseline, uniform average,
independent-background AOPC, per-fault AOPC, AOPC sensitivity to m, tau and K, probe
diagnostics, top-k overlap with H0, matched candidate similarity, dependence-robust
bootstraps, and the case-study alarm.
Output: results/tep_analysis.json, aopc_per_instance.npz, probe_diag.npz, mean_phi.npz.
Paper:  Tables 3, 5, 7, A.1; Figures 2-5; Sections 6.1-6.6.
"""
import numpy as np, json, glob, itertools, importlib
from scipy.stats import spearmanr, wilcoxon
from sklearn.cluster import KMeans
from common import *
import analysis_utils as V
AN = importlib.import_module('03_analyze_main')
runs = AN.runs; keys = AN.keys; idx, fault = AN.idx, AN.fault; n = AN.n; IMP = AN.IMP
probes = np.load('../results/probes.npz'); sp = np.load('../results/split.npz')
pred = lambda X: detector.predict(params, X)
km = KMeans(4, random_state=42, n_init=10).fit(Xlast); own = km.predict(d['Xte'][idx][:, -1, :].astype(np.float64))
assert (km.labels_ == regime_labels(4, 42)).all()
cand = ['H0'] + [k for k in keys if k.startswith('reg')]; qc = [keys.index(k) for k in cand]
def probe_scores(run, m=8):
    P = run['PHI'][:, qc]; pr = probes[f'm{m}']
    dp = np.take_along_axis(P, pr[:, None, :].repeat(len(qc), 1), 2).sum(2)
    return P, -np.abs(run[f'DA_m{m}'][:, None] - dp) / (np.abs(run['FX'] - run['V0'])[:, None] + 1e-6)
def methods(run, m=8, tau=50.0):
    M, _, _ = AN.method_phis(run, m, tau)
    P, c = probe_scores(run, m)
    M['Uniform'] = P.mean(1); M['Own-cluster'] = run['PHI'][np.arange(n), [keys.index(f'reg{o}') for o in own]]
    return M
res = {}
# ---------- rank fidelity and stability for the own-cluster and uniform baselines (20 runs) ----------
per = {}
for r in runs:
    for k, v in methods(r).items(): per.setdefault(k, []).append(v)
S = {k: AN.per_instance_scores(v) for k, v in per.items()}
res['fid_stab'] = {k: dict(fid=[round(x, 3) for x in AN.boot_ci(v[0])[:3]], stab=[round(x, 3) for x in AN.boot_ci(v[1])[:3]]) for k, v in S.items()}
res['fid_stab_paired'] = {f'{a} - {b}': dict(fid=AN.paired(S[a][0], S[b][0]), stab=AN.paired(S[a][1], S[b][1]))
                          for a, b in [('Own-cluster', 'H0'), ('Uniform', 'H0'), ('Ensemble', 'Own-cluster'), ('Ensemble', 'Uniform')]}
# ---------- AOPC: run backgrounds (main analysis) and independent backgrounds ----------
B_IND = d['Xte'][sp['cal'][np.random.RandomState(555).choice(len(sp['cal']), 16, replace=False)]]
MS = ['naive', 'H0', 'oracle', 'Selected', 'Ensemble', 'Uniform', 'Own-cluster', 'Rnd-Selected', 'Rnd-Ensemble']
AO = {m: np.zeros((10, n)) for m in MS}; AOI = {m: np.zeros((10, n)) for m in MS}; CURV = {m: np.zeros((10, n, 10)) for m in MS}
for r in range(10):
    M = methods(runs[r])
    for i, j in enumerate(idx):
        x = d['Xte'][j]; b = NORMAL_POOL[runs[r]['bg_rows'][i]]
        for m in MS:
            AO[m][r, i], CURV[m][r, i] = V.aopc_batch(pred, x, b, M[m][i]); AOI[m][r, i] = V.aopc_batch(pred, x, B_IND, M[m][i])[0]
    print('aopc run', r, flush=True)
ao = {m: v.mean(0) for m, v in AO.items()}; aoi = {m: v.mean(0) for m, v in AOI.items()}
np.savez('../results/aopc_per_instance.npz', **{f'run_{m}': v for m, v in ao.items()}, **{f'ind_{m}': v for m, v in aoi.items()},
         **{f'curve_{m}': CURV[m].mean(0) for m in MS})
old = np.load('../results/deletion_per_instance.npz')
res['aopc_reproduces_paper'] = {m: float(np.abs(ao[m] - old[m]).max()) for m in ['naive', 'H0', 'oracle', 'Selected', 'Ensemble', 'Rnd-Ensemble']}
comps = [('Ensemble', 'H0'), ('Uniform', 'H0'), ('Own-cluster', 'H0'), ('Ensemble', 'Uniform'), ('Ensemble', 'Own-cluster'),
         ('Ensemble', 'Rnd-Ensemble'), ('oracle', 'H0'), ('Selected', 'H0'), ('naive', 'Ensemble')]
for tag, A_ in [('aopc_runbg', ao), ('aopc_indbg', aoi)]:
    res[tag] = {m: [round(x, 3) for x in AN.boot_ci(v)[:3]] for m, v in A_.items()}
    res[tag + '_paired'] = {f'{a} - {b}': AN.paired(A_[a], A_[b]) for a, b in comps}
    res[tag + '_rel_gain_ens_vs_H0_pct'] = round(100 * (A_['Ensemble'].mean() - A_['H0'].mean()) / A_['H0'].mean(), 2)
# ---------- alarms only and per fault ----------
al = fault > 0
res['aopc_alarms'] = {m: round(float(ao[m][al].mean()), 3) for m in MS}
res['aopc_normal'] = {m: round(float(ao[m][~al].mean()), 3) for m in MS}
res['aopc_alarms_paired'] = {f'{a} - {b}': AN.paired(ao[a][al], ao[b][al]) for a, b in comps}
res['aopc_normal_paired'] = {f'{a} - {b}': AN.paired(ao[a][~al], ao[b][~al]) for a, b in comps[:3]}
res['aopc_per_fault'] = {int(f): dict(n=int((fault == f).sum()), H0=round(float(ao['H0'][fault == f].mean()), 3),
                                       Ensemble_minus_H0=AN.paired(ao['Ensemble'][fault == f], ao['H0'][fault == f]),
                                       Ensemble_minus_Rnd=AN.paired(ao['Ensemble'][fault == f], ao['Rnd-Ensemble'][fault == f]))
                         for f in [0] + tep_data.FAULTS}
# ---------- dependence-robust inference ----------
# clusters: instances from the same test run whose windows share samples (index gap < window length) are merged
order = np.argsort(idx); cl = np.zeros(n, int); cid = 0
for a, b in zip(order[:-1], order[1:]):
    cl[b] = cl[a] if (fault[a] == fault[b] and idx[b] - idx[a] < tep_data.W) else cl[a] + 1
cl[order[0]] = 0; cl = np.unique(cl, return_inverse=True)[1]
def cluster_boot(v, B=2000, seed=0):
    rng = np.random.RandomState(seed); u = np.unique(cl); sums = np.array([v[cl == c].sum() for c in u]); cnt = np.array([(cl == c).sum() for c in u])
    bs = np.array([sums[s].sum() / cnt[s].sum() for s in rng.randint(0, len(u), (B, len(u)))])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=round(float(v.mean()), 3), lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(p, 1 / B)))
def strat_boot(v, B=2000, seed=0):
    rng = np.random.RandomState(seed); groups = [np.where(fault == f)[0] for f in np.unique(fault)]
    bs = np.array([np.concatenate([v[g[rng.randint(0, len(g), len(g))]] for g in groups]).mean() for _ in range(B)])
    p = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(lo=round(float(np.percentile(bs, 2.5)), 3), hi=round(float(np.percentile(bs, 97.5)), 3), p=float(max(p, 1 / B)))
def run_level(a_runs, b_runs):  # per-run mean difference, t-interval across runs (detector fixed)
    dd = (a_runs - b_runs).mean(1); se = dd.std(ddof=1) / np.sqrt(len(dd)); return dict(mean=round(float(dd.mean()), 3), min=round(float(dd.min()), 3), max=round(float(dd.max()), 3), runs_positive=int((dd > 0).sum()), se=round(float(se), 4))
res['n_clusters'] = int(len(np.unique(cl))); res['max_cluster_size'] = int(np.bincount(cl).max())
res['robust_inference'] = {f'{a} - {b}': dict(cluster_bootstrap=cluster_boot(ao[a] - ao[b]), stratified_bootstrap=strat_boot(ao[a] - ao[b]),
                                              wilcoxon_p=float(wilcoxon(ao[a], ao[b]).pvalue), per_run=run_level(AO[a], AO[b]))
                           for a, b in [('Ensemble', 'H0'), ('Ensemble', 'Rnd-Ensemble'), ('oracle', 'H0'), ('Ensemble', 'Uniform'), ('Ensemble', 'Own-cluster'), ('Own-cluster', 'H0'), ('Uniform', 'H0')]}
res['robust_inference_stability'] = {f'{a} - {b}': cluster_boot(S[a][1] - S[b][1]) for a, b in [('Ensemble', 'H0'), ('Selected', 'H0'), ('Rnd-Ensemble', 'H0')]}
res['robust_inference_fid'] = {f'{a} - {b}': cluster_boot(S[a][0] - S[b][0]) for a, b in [('Ensemble', 'H0'), ('Selected', 'H0')]}
json.dump(res, open('../results/tep_analysis.json', 'w'), indent=1); print('part 1 saved', flush=True)
# ---------- AOPC sensitivity to m and tau (runs 0-4) ----------
sens = {}
for m in [4, 8, 12, 16]:
    for tau in [1.0, 10.0, 50.0, 200.0, np.inf]:
        v = np.zeros((5, n))
        for r in range(5):
            P, c = probe_scores(runs[r], m); w = V.ens_weights(c, tau); E = (w[:, :, None] * P).sum(1)
            v[r] = [V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], E[i])[0] for i, j in enumerate(idx)]
        h = AO['H0'][:5]; sens[f'm{m}_tau{tau}'] = dict(aopc=round(float(v.mean()), 3), minus_H0=AN.paired(v.mean(0), h.mean(0)))
    print('sens m', m, flush=True)
res['aopc_sensitivity_m_tau'] = sens
# ---------- AOPC across K (ksweep, runs 0-4) ----------
ks = {}
for K in [3, 5, 6]:
    v = np.zeros((5, n))
    for r in range(5):
        kr = np.load(f'../results/ksweep/run_{r:02d}.npz', allow_pickle=True); kk = list(kr['keys'])
        q = [k for k in kk if k.startswith(f'K{K}_')]
        P = np.concatenate([runs[r]['PHI'][:, [keys.index('H0')]], kr['PHI'][:, [kk.index(k) for k in q]]], 1)
        pr = probes['m8']; dp = np.take_along_axis(P, pr[:, None, :].repeat(P.shape[1], 1), 2).sum(2)
        c = -np.abs(runs[r]['DA_m8'][:, None] - dp) / (np.abs(runs[r]['FX'] - runs[r]['V0'])[:, None] + 1e-6)
        E = (V.ens_weights(c, 50.0)[:, :, None] * P).sum(1)
        v[r] = [V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], E[i])[0] for i, j in enumerate(idx)]
    ks[K] = dict(candidates=P.shape[1], aopc=round(float(v.mean()), 3), minus_H0=AN.paired(v.mean(0), AO['H0'][:5].mean(0)))
    print('K', K, flush=True)
ks[4] = dict(candidates=5, aopc=round(float(AO['Ensemble'][:5].mean()), 3), minus_H0=AN.paired(AO['Ensemble'][:5].mean(0), AO['H0'][:5].mean(0)))
res['aopc_by_K'] = ks
# ---------- probe diagnostics (runs 0-4): spread of c_k and relation to each candidate's AOPC ----------
CA = np.zeros((5, n, len(qc))); CK = np.zeros((5, n, len(qc)))
for r in range(5):
    P, c = probe_scores(runs[r]); CK[r] = c
    for i, j in enumerate(idx):
        for q in range(len(qc)): CA[r, i, q] = V.aopc_batch(pred, d['Xte'][j], NORMAL_POOL[runs[r]['bg_rows'][i]], P[i, q])[0]
rho = np.array([[spearmanr(CK[r, i], CA[r, i])[0] for i in range(n)] for r in range(5)])
best_by_aopc = CA.argmax(2); best_by_probe = CK.argmax(2)
spread = CK.max(2) - CK.min(2)
res['probe_diag'] = dict(
    c_median=round(float(np.median(CK)), 4), c_iqr=[round(float(np.percentile(CK, 25)), 4), round(float(np.percentile(CK, 75)), 4)],
    spread_median=round(float(np.median(spread)), 4), spread_iqr=[round(float(np.percentile(spread, 25)), 4), round(float(np.percentile(spread, 75)), 4)],
    rho_ck_vs_candidate_aopc_mean=round(float(np.nanmean(rho)), 3), rho_ci=[round(float(x), 3) for x in AN.boot_ci(np.nanmean(rho, 0))[1:3]],
    rho_alarms=round(float(np.nanmean(rho[:, al])), 3),
    probe_picks_best_aopc_candidate=round(float((best_by_aopc == best_by_probe).mean()), 3), chance=round(1 / len(qc), 3),
    candidate_aopc_range_median=round(float(np.median(CA.max(2) - CA.min(2))), 3),
    best_candidate_aopc_minus_H0=round(float((CA.max(2) - CA[:, :, 0]).mean()), 3),
    run_to_run_sd_of_ck=round(float(CK.std(0).mean()), 4), between_candidate_sd_of_ck=round(float(CK.std(2).mean()), 4))
# rank of probe-chosen candidate by AOPC
res['probe_diag']['oracle_by_aopc_minus_ensemble'] = round(float((CA.max(2) - AO['Ensemble'][:5]).mean()), 3)
np.savez('../results/probe_diag.npz', CK=CK, CA=CA)
# ---------- top-k overlap Ensemble vs H0 (run-averaged attributions) ----------
mean_phi = {m: np.mean([methods(r)[m] for r in runs], 0) for m in ['H0', 'Ensemble', 'Rnd-Ensemble']}
def topk(p, k): return [set(np.argsort(-p[i])[:k]) for i in range(n)]
ov = {}
for k in [3, 5, 10]:
    a, b, c_ = topk(mean_phi['Ensemble'], k), topk(mean_phi['H0'], k), topk(mean_phi['Rnd-Ensemble'], k)
    dif = np.array([a[i] != b[i] for i in range(n)]); jac = np.array([len(a[i] & b[i]) / len(a[i] | b[i]) for i in range(n)])
    ov[k] = dict(frac_differs_alarms=round(float(dif[al].mean()), 3), frac_differs_normal=round(float(dif[~al].mean()), 3),
                 mean_sensors_changed_alarms=round(float(np.mean([len(a[i] - b[i]) for i in np.where(al)[0]])), 2),
                 jaccard_alarms=round(float(jac[al].mean()), 3),
                 rnd_frac_differs_alarms=round(float(np.mean([c_[i] != b[i] for i in np.where(al)[0]])), 3))
# per-run (single-run attributions, as an operator would see) top-5
dif1 = np.mean([[set(np.argsort(-methods(r)['Ensemble'][i])[:5]) != set(np.argsort(-methods(r)['H0'][i])[:5]) for i in np.where(al)[0]] for r in runs[:10]])
dif0 = np.mean([[set(np.argsort(-runs[r]['PHI'][i, keys.index('H0')])[:5]) != set(np.argsort(-runs[r + 1]['PHI'][i, keys.index('H0')])[:5]) for i in np.where(al)[0]] for r in range(10)])
ov['single_run_top5'] = dict(ens_vs_H0_same_run=round(float(dif1), 3), H0_vs_H0_next_run=round(float(dif0), 3))
res['topk_overlap'] = ov
# ---------- matched candidate similarity ----------
def sim(a, b): return np.array([spearmanr(a[i], b[i])[0] for i in range(n)])
H0q = keys.index('H0'); regs = [keys.index(k) for k in keys if k.startswith('reg')]; rnds = [keys.index(k) for k in keys if k.startswith('rnd')]
pairs_ = [(r, r + 1) for r in range(0, 20, 2)]
def avg(fn): return np.mean([fn(a, b) for a, b in pairs_], 0)
ms = {}
ms['H0_runA_vs_H0_runB'] = avg(lambda a, b: sim(runs[a]['PHI'][:, H0q], runs[b]['PHI'][:, H0q]))
ms['H0_runA_vs_reg_runB'] = avg(lambda a, b: np.mean([sim(runs[a]['PHI'][:, H0q], runs[b]['PHI'][:, q]) for q in regs], 0))
ms['H0_runA_vs_rnd_runB'] = avg(lambda a, b: np.mean([sim(runs[a]['PHI'][:, H0q], runs[b]['PHI'][:, q]) for q in rnds], 0))
ms['H0_runA_vs_naive_runB'] = avg(lambda a, b: sim(runs[a]['PHI'][:, H0q], runs[b]['PHI'][:, keys.index('naive')]))
ms['H0_vs_reg_same_run'] = avg(lambda a, b: np.mean([sim(runs[a]['PHI'][:, H0q], runs[a]['PHI'][:, q]) for q in regs], 0))
ms['regk_runA_vs_regk_runB'] = avg(lambda a, b: np.mean([sim(runs[a]['PHI'][:, q], runs[b]['PHI'][:, q]) for q in regs], 0))
res['matched_similarity'] = {k: dict(alarms=round(float(v[al].mean()), 3), normal=round(float(v[~al].mean()), 3)) for k, v in ms.items()}
res['matched_similarity_paired_alarms'] = {
    'H0vsH0 - H0vsReg (across runs)': AN.paired(ms['H0_runA_vs_H0_runB'][al], ms['H0_runA_vs_reg_runB'][al]),
    'H0vsReg - H0vsRnd (across runs)': AN.paired(ms['H0_runA_vs_reg_runB'][al], ms['H0_runA_vs_rnd_runB'][al])}
# ---------- case study ----------
res['case_mean_phi_saved'] = True
np.savez('../results/mean_phi.npz', **mean_phi, idx=idx, fault=fault, own=own)
json.dump(res, open('../results/tep_analysis.json', 'w'), indent=1); print('done', flush=True)
