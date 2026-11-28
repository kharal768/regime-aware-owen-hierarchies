"""Train the two-layer LSTM fault detector on TEP and set its alarm threshold.

Split: training = d00 + faulty training runs; calibration = d00_te[:480];
test = d00_te[480:] + faulty test runs. The threshold is set on held-out normal data.
Input:  data/*.dat.  Optional argument: number of epochs (default 8).
Output: results/detector.pkl, results/split.npz, results/detector_performance.json.
Paper:  Section 5.1 (detector, false-alarm and detection rates).
"""
import numpy as np, json, sys
import tep_data, detector
d = tep_data.load()
n0 = (d['fte'] == 0) & (np.arange(len(d['Xte'])) < 951)          # d00_te windows
idx0 = np.where(n0)[0]; cal = idx0[:470]; te_norm = idx0[480:]
is_fault_run = np.arange(len(d['Xte'])) >= 951
test_mask = np.zeros(len(d['Xte']), bool); test_mask[te_norm] = True; test_mask[is_fault_run] = True
ep = int(sys.argv[1]) if len(sys.argv) > 1 else 8
p = detector.train(d['Xtr'], d['ytr'], epochs=ep, lr=1e-3)
detector.save(p, '../results/detector.pkl')
z = np.asarray(detector.predict(p, d['Xte']))
thr = float(np.quantile(z[cal], 0.99))
alarm = z > thr
rep = dict(epochs=ep, threshold_logit=thr,
           FAR_d00te_heldout=float(alarm[te_norm].mean()),
           FAR_prefault_windows_of_fault_runs=float(alarm[is_fault_run & (d['yte'] == 0)].mean()))
for f in tep_data.FAULTS:
    rep[f'DR_fault_{f}'] = float(alarm[d['fte'] == f].mean())
print(json.dumps(rep, indent=1)); json.dump(rep, open('../results/detector_performance.json', 'w'), indent=1)
np.savez('../results/split.npz', cal=cal, te_norm=te_norm, test_mask=test_mask, thr=thr)
