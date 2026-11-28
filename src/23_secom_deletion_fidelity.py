"""SECOM deletion fidelity (AOPC, runs 0-9), own-cluster and uniform baselines, probe
diagnostics and matched similarity, from the attributions saved by 19_secom_attributions.py.
Output: results/secom/secom_deletion_fidelity.json.   Paper: Table A.4, Section 6.5.
"""
import numpy as np, json, itertools, os, types, time
import jax, jax.numpy as jnp, optax
from scipy.stats import spearmanr, chi2_contingency
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform
from sklearn.cluster import KMeans
import attribution as A
D0 = '../data/secom'; OUT = '../results/secom'; os.makedirs(OUT, exist_ok=True)
X = np.genfromtxt(f'{D0}/secom.data'); y = (np.genfromtxt(f'{D0}/secom_labels.data', usecols=0) > 0).astype(float)
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
itr, ite = train_test_split(np.arange(len(X)), test_size=0.3, stratify=y, random_state=0)
ntr = len(itr); Xtr, Xte, ytr, yte = X[itr], X[ite], y[itr], y[ite]
keep = (np.isnan(Xtr).mean(0) < 0.4) & (np.nanstd(Xtr, 0) > 1e-8)
Xtr, Xte = Xtr[:, keep], Xte[:, keep]; med = np.nanmedian(Xtr, 0)
Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-8; Xtr = (Xtr - mu) / sd; Xte = np.clip((Xte - mu) / sd, -10, 10)
corr = np.array([abs(np.corrcoef(Xtr[:, j], ytr)[0, 1]) for j in range(Xtr.shape[1])])
D = 30; sel = np.argsort(-np.nan_to_num(corr))[:D]; Xtr, Xte = Xtr[:, sel].astype(np.float32), Xte[:, sel].astype(np.float32)
info = dict(split='stratified 70/30 (seed 0)', n_train=int(ntr), n_test=int(len(Xte)), fails_train=int(ytr.sum()),
            fails_test=int(yte.sum()), features_after_cleaning=int(keep.sum()), features_used=D,
            detector='random forest, 200 trees, min_samples_leaf=5, balanced; explained output = logit of P(fail)')
RF = RandomForestClassifier(200, class_weight='balanced_subsample', min_samples_leaf=5, random_state=0, n_jobs=1).fit(Xtr, ytr)
def pred(_, Xw):
    q = RF.predict_proba(np.asarray(Xw).reshape(len(Xw), -1))[:, 1]; q = np.clip(q, 1e-3, 1 - 1e-3)
    return np.log(q / (1 - q))
p = None
A.detector = types.SimpleNamespace(predict=pred)
info['test_AUC'] = float(roc_auc_score(yte, pred(None, Xte))); print(info, flush=True)


R0 = np.load(f'{OUT}/secom_runs.npz', allow_pickle=True)
PHI, FX, V0, DA, idx, cls, probe, keys = [R0[k] for k in ['PHI', 'FX', 'V0', 'DA', 'idx', 'cls', 'probe', 'keys']]; keys = list(keys)
assert np.allclose(R0['Xte'], Xte); POOL = Xtr[ytr == 0]; n = len(idx); D = PHI.shape[-1]; R = PHI.shape[0]
import analysis_utils as V
predj = lambda X: pred(None, np.asarray(X))
lab = R0['lab']; own = None
from sklearn.cluster import KMeans
km = KMeans(3, random_state=42, n_init=10).fit(Xtr); own = km.predict(Xte[idx]); assert (km.labels_ == lab).all()
def combine(r, prefix, tau=50.0):
    cand = ['H0'] + [k for k in keys if k.startswith(prefix)]; q = [keys.index(k) for k in cand]; P = PHI[r][:, q]
    dp = np.take_along_axis(P, probe[:, None, :].repeat(len(q), 1), 2).sum(2)
    c = -np.abs(DA[r][:, None] - dp) / (np.abs(FX[r] - V0[r])[:, None] + 1e-6)
    w = V.ens_weights(c, tau); return P[np.arange(n), c.argmax(1)], (w[:, :, None] * P).sum(1), P.mean(1), c, P
RR = 10; MS = ['naive', 'H0', 'oracle', 'Selected', 'Ensemble', 'Uniform', 'Own-cluster', 'Rnd-Ensemble', 'Rnd-Uniform', 'Random order']
AO = {m: np.zeros((RR, n)) for m in MS}; CK = []; CA = []
for r in range(RR):
    rows = np.random.RandomState(r).choice(len(POOL), (n, 4))
    sel, ens, uni, c, P = combine(r, 'reg'); _, rens, runi, _, _ = combine(r, 'rnd')
    M = {k: PHI[r][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M.update(Selected=sel, Ensemble=ens, Uniform=uni, **{'Rnd-Ensemble': rens, 'Rnd-Uniform': runi})
    M['Own-cluster'] = np.stack([PHI[r][i, keys.index(f'reg{own[i]}')] if f'reg{own[i]}' in keys else PHI[r][i, keys.index('H0')] for i in range(n)])
    M['Random order'] = np.random.RandomState(77 + r).rand(n, D)
    ca = np.zeros((n, P.shape[1]))
    for i, j in enumerate(idx):
        x = Xte[j][None]; b = POOL[rows[i]][:, None, :]
        for m in MS: AO[m][r, i] = V.aopc_batch(predj, x, b, M[m][i])[0]
        if r < 5:
            for q in range(P.shape[1]): ca[i, q] = V.aopc_batch(predj, x, b, P[i, q])[0]
    if r < 5: CK.append(c); CA.append(ca)
    print('secom aopc run', r, flush=True)
from scipy.stats import spearmanr
ao = {m: v.mean(0) for m, v in AO.items()}
def ci(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bs
def paired(a, b):
    (m, bs) = ci(a - b); pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=m[0], lo=m[1], hi=m[2], p=float(max(pv, 1 / 2000)))
CK = np.stack(CK); CA = np.stack(CA)
rho = np.array([[spearmanr(CK[r, i], CA[r, i])[0] for i in range(n)] for r in range(5)])
# matched similarity across runs
H0q = keys.index('H0'); regs = [keys.index(k) for k in keys if k.startswith('reg')]
sim = lambda a, b: np.mean([spearmanr(a[i], b[i])[0] for i in range(n)])
ms = dict(H0_vs_H0_across=np.mean([sim(PHI[r][:, H0q], PHI[r + 1][:, H0q]) for r in range(0, 20, 2)]),
          H0_vs_reg_across=np.mean([np.mean([sim(PHI[r][:, H0q], PHI[r + 1][:, q]) for q in regs]) for r in range(0, 20, 2)]),
          H0_vs_reg_same=np.mean([np.mean([sim(PHI[r][:, H0q], PHI[r][:, q]) for q in regs]) for r in range(0, 20, 2)]))
res = dict(n=int(n), own_cluster_sizes=np.bincount(own, minlength=3).tolist(), aopc={m: ci(v)[0] for m, v in ao.items()},
           paired={f'{a} - {b}': paired(ao[a], ao[b]) for a, b in [('Ensemble', 'H0'), ('Uniform', 'H0'), ('Own-cluster', 'H0'), ('oracle', 'H0'),
                   ('Ensemble', 'Rnd-Ensemble'), ('Uniform', 'Rnd-Uniform'), ('naive', 'H0'), ('Ensemble', 'Uniform')]},
           aopc_failures={m: round(float(v[cls == 1].mean()), 3) for m, v in ao.items()},
           probe_diag=dict(rho_ck_vs_candidate_aopc=round(float(np.nanmean(rho)), 3), picks_best=round(float((CK.argmax(2) == CA.argmax(2)).mean()), 3), chance=round(1 / CK.shape[2], 3)),
           matched_similarity={k: round(float(v), 3) for k, v in ms.items()},
           rel_gain_ens_vs_H0_pct=round(100 * (ao['Ensemble'].mean() - ao['H0'].mean()) / ao['H0'].mean(), 2))
json.dump(res, open(f'{OUT}/secom_deletion_fidelity.json', 'w'), indent=1); print(json.dumps(res, indent=1))
