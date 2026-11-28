"""Second dataset: SECOM (UCI semiconductor manufacturing), attributions for all methods.

Stratified 70/30 split; features with >40% missing values or zero variance dropped; median
imputation and standardisation fitted on the training part; features retained by absolute
point-biserial correlation with the label; class-balanced random forest (logit of P(fail)
explained). 20 runs (environment variable R).
Input:  data/secom/.  Output: results/secom/secom_runs.npz, secom_attribution_summary.json.
Paper:  Table A.4.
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

# ---- instances, hierarchies ----
rng = np.random.RandomState(2026)
fails = np.where(yte == 1)[0]; passes = rng.choice(np.where(yte == 0)[0], len(fails), replace=False)
idx = np.concatenate([fails, passes]); cls = yte[idx].astype(int); n = len(idx); info['n_explained'] = int(n)
W = lambda a: a[:, None, :]                                    # tabular -> (T=1) windows
POOL = Xtr[ytr == 0]
def ward(Xs, feats):
    c = np.nan_to_num(np.corrcoef(Xs[:, feats].T)); Dm = 1 - np.abs(c); np.fill_diagonal(Dm, 0)
    return A.Tree(linkage(squareform(np.clip((Dm + Dm.T) / 2, 0, None), checks=False), 'ward'), feats)
K = 3; lab = KMeans(K, random_state=42, n_init=10).fit_predict(Xtr); info['cluster_sizes'] = np.bincount(lab).tolist()
perm = np.random.RandomState(7).permutation(ntr); rlab = np.empty(ntr, int); s0 = 0
for k in range(K): m = (lab == k).sum(); rlab[perm[s0:s0 + m]] = k; s0 += m
F = np.arange(D)
def libs(feats):
    L = {'naive': A.FlatTree(feats), 'H0': ward(Xtr, feats)}
    for k in range(K):
        if (lab == k).sum() >= 50: L[f'reg{k}'] = ward(Xtr[lab == k], feats); L[f'rnd{k}'] = ward(Xtr[rlab == k], feats)
    return L
LIB = libs(F); ORA = {c: ward(Xtr[ytr == c], F) for c in [0, 1]}
keys = ['naive', 'H0', 'oracle'] + [k for k in LIB if k[:3] in ('reg', 'rnd')]; info['library'] = keys
probe = np.stack([np.random.RandomState(1000 + i).choice(D, 8, replace=False) for i in range(n)])
def f1(x): return float(np.asarray(pred(p, W(x[None])))[0])
def mval(x, bgs, fs):
    Xm = np.repeat(W(x[None]), len(bgs), 0).copy(); Xm[:, 0, fs] = bgs[:, 0, fs]; return float(np.asarray(pred(p, Xm)).mean())

# ---- runs ----
R = int(os.environ.get("R", 20)); PHI = np.zeros((R, n, len(keys), D)); FX = np.zeros((R, n)); V0 = np.zeros((R, n)); DA = np.zeros((R, n))
t = time.time()
for r in range(R):
    rr = np.random.RandomState(r); rows = rr.choice(len(POOL), (n, 4))
    for i, j in enumerate(idx):
        x = W(Xte[j][None])[0]; bgs = W(POOL[rows[i]])
        for q, k in enumerate(keys):
            PHI[r, i, q] = A.owen(p, x, bgs, ORA[cls[i]] if k == 'oracle' else LIB[k], 8, rr, D=D)
        FX[r, i] = f1(Xte[j]); V0[r, i] = float(np.asarray(pred(p, bgs)).mean()); DA[r, i] = FX[r, i] - mval(Xte[j], bgs, probe[i])
print('runs done', round(time.time() - t), 's', flush=True)
np.savez(f'{OUT}/secom_runs.npz', PHI=PHI, FX=FX, V0=V0, DA=DA, idx=idx, cls=cls, probe=probe, keys=keys, Xte=Xte, POOL=POOL, lab=lab, Xtr=Xtr)
B20 = W(POOL[np.random.RandomState(999).choice(len(POOL), 20, replace=False)])
IMP = np.array([[f1(Xte[j]) - mval(Xte[j], B20, [s]) for s in range(D)] for j in idx])

def combine(r, prefix, tau=50.0):
    cand = ['H0'] + [k for k in keys if k.startswith(prefix)]; q = [keys.index(k) for k in cand]; P = PHI[r][:, q]
    dp = np.take_along_axis(P, probe[:, None, :].repeat(len(q), 1), 2).sum(2)
    c = -np.abs(DA[r][:, None] - dp) / (np.abs(FX[r] - V0[r])[:, None] + 1e-6)
    ks = c.argmax(1); w = np.exp(tau * (c - c.max(1, keepdims=True))); w /= w.sum(1, keepdims=True)
    return P[np.arange(n), ks], (w[:, :, None] * P).sum(1), ks, cand
per = {}
for r in range(R):
    M = {k: PHI[r][:, keys.index(k)] for k in ['naive', 'H0', 'oracle']}
    M['Selected'], M['Ensemble'], _, _ = combine(r, 'reg'); M['Rnd-Selected'], M['Rnd-Ensemble'], _, _ = combine(r, 'rnd')
    for k, v in M.items(): per.setdefault(k, []).append(v)
def scores(ph):
    fid = np.nan_to_num(np.mean([[spearmanr(q[i], IMP[i])[0] for i in range(n)] for q in ph], 0))
    top = [np.argsort(-np.abs(q), 1)[:, :10] for q in ph]
    stab = np.array([np.mean([len(set(a[i]) & set(b[i])) / len(set(a[i]) | set(b[i])) for a, b in itertools.combinations(top, 2)]) for i in range(n)])
    return fid, stab
S = {k: scores(v) for k, v in per.items()}
def ci(v, B=2000):
    bs = v[np.random.RandomState(0).randint(0, len(v), (B, len(v)))].mean(1)
    return [round(float(v.mean()), 3), round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], bs
def paired(a, b):
    (m, bs) = ci(a - b); pv = 2 * min((bs <= 0).mean(), (bs >= 0).mean()); return dict(diff=m[0], lo=m[1], hi=m[2], p=float(max(pv, 1 / 2000)))
res = dict(info=info, table={k: dict(fid=ci(v[0])[0], stab=ci(v[1])[0]) for k, v in S.items()})
res['paired'] = {f'{a} - {b}': dict(fid=paired(S[a][0], S[b][0]), stab=paired(S[a][1], S[b][1]))
                 for a, b in [('Ensemble', 'H0'), ('Selected', 'H0'), ('Ensemble', 'oracle'), ('Ensemble', 'naive'), ('Ensemble', 'Rnd-Ensemble')]}
_, _, ks, cand = combine(0, 'reg'); T = np.array([[np.sum((cls == c) & (ks == q)) for q in range(len(cand))] for c in [0, 1]])
res['selection'] = dict(candidates=cand, by_class=T.tolist())
json.dump(res, open(f'{OUT}/secom_attribution_summary.json', 'w'), indent=1); print(json.dumps(res, indent=1))
