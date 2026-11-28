"""TEP data loading, standardisation and windowing (Braatz benchmark)."""
import numpy as np, os
DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
FAULTS = [1, 2, 4, 6, 8, 11, 13, 14]
W = 10            # window length (samples; 3 min each -> 30 min)
FAULT_ONSET_TEST = 160  # faults introduced after sample 160 in *_te.dat

def _load(name):
    a = np.loadtxt(os.path.join(DATA, name))
    return a.T if a.shape[0] == 52 else a

def windows(a):
    return np.stack([a[i:i + W] for i in range(len(a) - W + 1)])

def load():
    tr0 = _load('d00.dat')
    mu, sd = tr0.mean(0), tr0.std(0) + 1e-8
    z = lambda a: (a - mu) / sd
    Xtr, ytr, ftr = [windows(z(tr0))], [np.zeros(len(tr0) - W + 1)], [np.zeros(len(tr0) - W + 1)]
    for f in FAULTS:
        w = windows(z(_load(f'd{f:02d}.dat')))
        Xtr.append(w); ytr.append(np.ones(len(w))); ftr.append(np.full(len(w), f))
    te0 = windows(z(_load('d00_te.dat')))
    Xte, yte, fte = [te0], [np.zeros(len(te0))], [np.zeros(len(te0))]
    for f in FAULTS:
        w = windows(z(_load(f'd{f:02d}_te.dat')))
        end = np.arange(len(w)) + W  # index (exclusive) of last sample
        lab = (end > FAULT_ONSET_TEST).astype(float)
        Xte.append(w); yte.append(lab); fte.append(np.where(lab > 0, f, 0))
    cat = lambda L: np.concatenate(L).astype(np.float32)
    return dict(Xtr=cat(Xtr), ytr=cat(ytr), ftr=cat(ftr),
                Xte=cat(Xte), yte=cat(yte), fte=cat(fte), mu=mu, sd=sd)
