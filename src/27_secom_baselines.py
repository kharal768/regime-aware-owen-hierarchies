"""SECOM rank fidelity and stability of the uniform and own-cluster baselines (20 runs),
from the attributions saved by 19_secom_attributions.py.
Output: results/secom/secom_baselines.json.   Paper: Table A.4.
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

import itertools
from scipy.stats import spearmanr
B20 = POOL[np.random.RandomState(999).choice(len(POOL), 20, replace=False)][:, None, :]
f1 = lambda x: float(pred(None, x[None, None, :])[0])
def mval(x, fs):
    Xm = np.repeat(x[None, None, :], 20, 0).copy(); Xm[:, 0, fs] = B20[:, 0, fs]; return float(pred(None, Xm).mean())
IMP = np.array([[f1(Xte[j]) - mval(Xte[j], [q]) for q in range(D)] for j in idx])
def scores(ph):
    fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[i])[0] for i in range(n)] for q in ph], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in ph]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
    return fid, stab
def ci(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]
U = [combine(r, 'reg')[2] for r in range(R)]
OC = [np.stack([PHI[r][i, keys.index(f'reg{own[i]}')] for i in range(n)]) for r in range(R)]
H = [PHI[r][:, keys.index('H0')] for r in range(R)]
S = {k: scores(v) for k, v in [('Uniform', U), ('Own', OC), ('H0', H)]}
res = {k: dict(fid=ci(v[0]), stab=ci(v[1])) for k, v in S.items()}
res['stab_U_minus_H0'] = ci(S['Uniform'][1] - S['H0'][1]); res['fid_U_minus_H0'] = ci(S['Uniform'][0] - S['H0'][0])
json.dump(res, open(f'{OUT}/secom_baselines.json', 'w'), indent=1); print(res)
