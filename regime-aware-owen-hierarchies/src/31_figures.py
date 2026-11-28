"""Figures 2-5 and A.1 of the paper, from the result files written by scripts 03-30.
Output: results/fig2_rq1_summary.pdf, fig3_temperature.pdf, fig4_diagnostics.pdf,
fig5_case_fault6.pdf, figA1_coherence.pdf.
"""
import numpy as np, json, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8})
R = '../results/'; T = json.load(open(R + 'tep_analysis.json')); RU = json.load(open(R + 'random_uniform_20runs.json'))
FU = json.load(open(R + 'uniform_controls.json')); M = json.load(open(R + 'main_results.json'))
order = ['naive', 'H0', 'oracle', 'Own-cluster', 'Selected', 'Ensemble', 'Uniform', 'Rnd-Ensemble', 'Rnd-Uniform']
lab = ['Naive SHAP', '$H_0$', 'Oracle', 'Own-cluster', 'Selected', 'Ensemble', 'Uniform avg.', 'Rand.-Ensemble', 'Rand.-Uniform']
col = ['#777777', '#4c72b0', '#c44e52', '#937860', '#8172b2', '#55a868', '#1b7837', '#dd8452', '#b8a13a']
def fs(m, k):
    if m == 'Rnd-Uniform': return RU['rndU'][k]
    return T['fid_stab'][m][k]
def ao(m): return T['aopc_runbg'][m] if m != 'Rnd-Uniform' else FU['aopc']['Rnd-Uniform']
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0))
for a, (yl, get) in zip(ax, [('Rank fidelity (Spearman $\\rho$)', lambda m: fs(m, 'fid')), ('Deletion fidelity (AOPC, logits)', ao), ('Stability (top-10 Jaccard)', lambda m: fs(m, 'stab'))]):
    for i, m in enumerate(order):
        v = get(m); a.errorbar(i, v[0], yerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt='o', color=col[i], capsize=3, ms=4)
    a.axhline(get('H0')[0], ls='--', lw=.8, color='#4c72b0'); a.set_ylabel(yl)
    a.set_xticks(range(len(order))); a.set_xticklabels(lab, rotation=55, ha='right'); a.grid(axis='y', lw=.3, alpha=.5)
for a, t in zip(ax, ['(a)', '(b)', '(c)']): a.set_title(t, loc='left')
plt.tight_layout(); plt.savefig(R + 'fig2_rq1_summary.pdf'); plt.close()
# ---- Fig 4 (file fig3_temperature.pdf): temperature, AOPC gain and stability ----
sw = M['exp5_sweep']; S = T['aopc_sensitivity_m_tau']; taus = ['1.0', '10.0', '50.0', '200.0', 'inf']; xt = [1, 10, 50, 200, 1000]
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
for m, c in zip([4, 8, 12, 16], ['#9ecae1', '#4292c6', '#2171b5', '#08306b']):
    ax[0].plot(xt, [S[f'm{m}_tau{t}']['minus_H0']['diff'] for t in taus], 'o-', color=c, ms=3.5, lw=1.2, label=f'$m={m}$')
    ax[1].plot(xt, [sw[f'm={m},tau={t}']['ens_stab'] for t in taus], 'o-', color=c, ms=3.5, lw=1.2, label=f'$m={m}$')
ax[1].axhline(M['table1']['H0']['stab'][0], color='#4c72b0', ls='--', lw=1.1, label='$H_0$')
ax[1].axhline(M['table1']['Rnd-Ensemble']['stab'][0], color='#dd8452', ls='-.', lw=1.1, label='Rand.-Ens. ($\\tau=50$)')
ax[0].axhline(0, color='#4c72b0', ls='--', lw=1.1)
for a in ax:
    a.set_xscale('log'); a.set_xticks(xt); a.set_xticklabels(['1', '10', '50', '200', r'$\infty$']); a.minorticks_off()
    a.set_xlabel(r'Temperature $\tau$ ($\infty$: hard selection)'); a.grid(lw=.3, alpha=.5)
ax[0].set_ylabel('AOPC gain over $H_0$ (logits, runs 1--5)'); ax[1].set_ylabel('Stability (top-10 Jaccard, 20 runs)')
ax[0].set_title('(a) Deletion fidelity', loc='left'); ax[1].set_title('(b) Stability', loc='left'); ax[0].legend(frameon=False, loc='upper right'); ax[1].legend(frameon=False, loc='lower left', ncol=2, fontsize=7)
plt.tight_layout(); plt.savefig(R + 'fig3_temperature.pdf'); plt.close()
# ---- Fig 3 (file fig4_diagnostics.pdf): probe diagnostics and matched similarity ----
pd_ = np.load(R + 'probe_diag.npz'); CK, CA = pd_['CK'], pd_['CA']
from scipy.stats import spearmanr
rho = np.nanmean([[spearmanr(CK[r, i], CA[r, i])[0] for i in range(CK.shape[1])] for r in range(5)], 0)
C = json.load(open(R + 'cnn_analysis.json')); SE = json.load(open(R + 'secom/secom_deletion_fidelity.json'))
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9))
ax[0].hist(rho[~np.isnan(rho)], bins=np.linspace(-1, 1, 21), color='#8172b2', alpha=.85); ax[0].axvline(0, color='k', lw=.8)
ax[0].set_xlabel('Spearman $\\rho$ between probe score $c_k$ and\ncandidate deletion fidelity (per instance)'); ax[0].set_ylabel('Instances'); ax[0].set_title('(a) Is the probe informative? (TEP, LSTM)', loc='left')
ms = T['matched_similarity']
groups = [('TEP-LSTM', ms['H0_runA_vs_H0_runB']['alarms'], ms['H0_runA_vs_reg_runB']['alarms'], ms['H0_runA_vs_rnd_runB']['alarms']),
          ('TEP-CNN', C['matched_similarity']['H0_vs_H0_across']['alarms'], C['matched_similarity']['H0_vs_reg_across']['alarms'], C['matched_similarity']['H0_vs_rnd_across']['alarms']),
          ('SECOM-RF', SE['matched_similarity']['H0_vs_H0_across'], SE['matched_similarity']['H0_vs_reg_across'], np.nan)]
w = .26
for i, (g, a_, b_, c_) in enumerate(groups):
    ax[1].bar(i - w, a_, w, color='#4c72b0', label='$H_0$ vs $H_0$ (rerun)' if i == 0 else None)
    ax[1].bar(i, b_, w, color='#55a868', label='$H_0$ vs regime hierarchy' if i == 0 else None)
    if not np.isnan(c_): ax[1].bar(i + w, c_, w, color='#dd8452', label='$H_0$ vs random-partition' if i == 0 else None)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([g[0] for g in groups]); ax[1].set_ylim(0.5, 1.22); ax[1].set_yticks([0.5,0.6,0.7,0.8,0.9,1.0]); ax[1].set_ylabel('Mean Spearman $\\rho$ (alarms;\nSECOM: all instances)')
ax[1].set_title('(b) Do hierarchies differ beyond rerun noise?', loc='left'); ax[1].legend(frameon=False, loc='upper center', ncol=2, fontsize=7.5); ax[1].grid(axis='y', lw=.3, alpha=.5)
plt.tight_layout(); plt.savefig(R + 'fig4_diagnostics.pdf'); plt.close()
# ---- Fig A.1: coherence, rebuilt vs pruned ----
CP = json.load(open(R + 'coherence_pruned.json')); mm = ['naive', 'H0', 'Selected', 'Ensemble']; ml = ['Naive SHAP', '$H_0$', 'Selected', 'Ensemble']
fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.8), sharey=True)
for a, tag, ttl in [(ax[0], 'low', '(a) Low-importance removed sensor'), (ax[1], 'important', '(b) Important removed sensor')]:
    for i, m in enumerate(mm):
        a.bar(i - .27, CP[tag]['rebuilt']['pooled'][m]['median'], .25, color='#f4a582', label='Trees rebuilt' if i == 0 else None)
        a.bar(i, CP[tag]['pruned']['pooled'][m]['median'], .25, color='#c44e52', label='Trees pruned' if i == 0 else None)
        a.bar(i + .27, CP[tag]['pruned']['pooled'][m]['noise'], .25, color='#999999', label='Noise floor' if i == 0 else None)
    a.set_xticks(range(4)); a.set_xticklabels(ml); a.set_title(ttl, loc='left'); a.grid(axis='y', lw=.3, alpha=.5)
ax[0].set_ylabel('Median change of $\\phi_T$ (%)'); ax[1].legend(frameon=False, loc='upper left')
plt.tight_layout(); plt.savefig(R + 'figA1_coherence.pdf'); plt.close()
# ---- Fig 5: case study ----
MP = np.load(R + 'mean_phi.npz'); P = np.load(R + 'aopc_per_instance.npz')
names = [f'XMEAS({i})' for i in range(1, 42)] + [f'XMV({i})' for i in range(1, 12)]
fig, ax = plt.subplots(1, 3, figsize=(7.4, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
i0 = 60; top = list(np.argsort(-MP['H0'][i0])[:8]); te = list(np.argsort(-MP['Ensemble'][i0])[:8])
for a, key, ttl, c in [(ax[0], 'H0', '(a) $H_0$', '#4c72b0'), (ax[1], 'Ensemble', '(b) Regime ensemble', '#55a868')]:
    o = np.argsort(-MP[key][i0])[:8][::-1]; a.barh(range(8), MP[key][i0][o], color=c); a.set_yticks(range(8)); a.set_yticklabels([names[s] for s in o]); a.set_title(ttl, loc='left')
    a.set_xlabel('Mean attribution (logits)'); a.grid(axis='x', lw=.3, alpha=.5)
k = np.arange(1, 11)
for key, lb, c in [('H0', '$H_0$', '#4c72b0'), ('Ensemble', 'Ensemble', '#55a868'), ('Uniform', 'Uniform avg.', '#1b7837'), ('naive', 'Naive SHAP', '#777777')]:
    ax[2].plot(k, P[f'curve_{key}'][i0], 'o-', ms=3, lw=1.2, color=c, label=lb)
ax[2].set_xlabel('Sensors removed ($k$)'); ax[2].set_ylabel('Logit drop $f(\\mathbf{x})-v(\\mathcal{D}\\setminus\\mathrm{top}_k)$'); ax[2].set_title('(c) Deletion curve', loc='left'); ax[2].legend(frameon=False); ax[2].grid(lw=.3, alpha=.5)
plt.tight_layout(); plt.savefig(R + 'fig5_case_fault6.pdf'); plt.close()
print('ok')
