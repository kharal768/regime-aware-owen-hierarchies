# Regime-aware sensor hierarchies for Owen-value explanations of fault-detector alarms

This repository contains the code that reproduces the tables, figures and numbers of the paper

> M. Imran, Z. He, F. S. Zaidi, S. M. Anwar and X. Hu. *Do Regime-Aware Sensor Hierarchies Improve Owen-Value Explanations of
> Fault-Detector Alarms? A Controlled, Uncertainty-Aware Evaluation.*

Owen values explain a detector alarm by restricting Shapley coalitions to a sensor hierarchy.
The code builds a library of candidate hierarchies (a general Ward hierarchy and one per
unsupervised K-means operating regime). It then explains the alarms of an LSTM and a CNN
fault detector on the Tennessee Eastman Process (TEP) and of a random-forest detector on SECOM. Each method is
evaluated by rank fidelity, deletion fidelity (AOPC), stability and coherence under sensor removal,
with bootstrap confidence intervals. The methods compared are hard selection, probe-weighted
ensembling, the uniform average and the own-cluster hierarchy, against the general hierarchy,
naive SHAP and random-partition controls.

## Layout

```
.
├── src/            analysis scripts (run in numerical order) and shared modules
├── data/           place the raw TEP and SECOM files here (see data/README.md)
├── results/        all outputs are written here (created by the scripts)
├── requirements.txt
└── README.md
```

Shared modules in `src/`:

| Module | Content |
|---|---|
| `tep_data.py` | TEP loading, standardisation and 10-sample windowing |
| `detector.py` | Two-layer LSTM detector in JAX (training, threshold, prediction) |
| `attribution.py` | Monte Carlo Owen values over binary hierarchies and unconstrained Shapley values, with antithetic orderings |
| `common.py` | Shared TEP set-up: detector, explained instances, background pool, hierarchy libraries |
| `analysis_utils.py` | Pruned-hierarchy sampler, batched deletion AOPC, ensemble weights |

## Installation

Python 3.13 was used.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

All computations run on CPU.

## Data

Neither dataset is redistributed here. `data/README.md` explains where to download the
TEP (Braatz release) and SECOM (UCI) files and how to check them against `data/SHA256SUMS.txt`.

## Running

Run every script from inside `src/`. The scripts read `../data/` and write to `../results/`.

```
cd src
python 01_train_lstm_detector.py
python 02_compute_attributions.py $(seq 0 19)      # 20 stability runs
python 03_analyze_main.py
python 04_coherence_rebuilt.py
python 05_k_sweep.py
python 06_sampling_budget.py
python 07_analyze_robustness.py
python 08_deletion_fidelity.py
python 09_equal_compute_h0.py
python 10_coherence_important.py
python 11_train_cnn_detector.py
python 12_equal_compute_aopc.py
python 13_analyze_coherence_important.py
python 14_equal_budget_shap.py
python 15_coherence_pruned.py
for s in 1 2 3; do python 16_retrain_lstm.py $s; done
python 17_analyze_tep.py
python 18_cnn_attributions.py
python 19_secom_attributions.py
python 20_toy_example.py
python 21_uniform_controls.py
python 22_random_uniform_20runs.py
python 23_secom_deletion_fidelity.py
python 24_analyze_cnn.py
python 25_analyze_coherence_pruned.py
python 26_analyze_retrain.py
python 27_secom_baselines.py
for s in 1 2 3; do python 28_equal_shap_retrain.py $s; done
python 29_check_proposition1.py
python 30_case_deviations.py
python 31_figures.py
```

The attribution scripts (02, 04-06, 09-11, 14-16, 18, 19) take most of the time. The analysis
scripts only read their stored outputs. All random seeds are fixed in the code.

## Scripts and the paper

| Script | Produces | Paper |
|---|---|---|
| `01_train_lstm_detector.py` | `detector.pkl`, `split.npz`, `detector_performance.json` | Sec. 5.1 |
| `02_compute_attributions.py` | `instances.npz`, `probes.npz`, `runs/` | inputs to Sec. 6 |
| `03_analyze_main.py` | `main_results.json`, `occlusion_importance.npy` | Table A.1, Table 3, Fig. 4 |
| `04_coherence_rebuilt.py` | `coherence/` | Table 6, Fig. A.1 |
| `05_k_sweep.py` | `ksweep/` | Sec. 6.5 |
| `06_sampling_budget.py` | `budget/` | Table A.2 |
| `07_analyze_robustness.py` | `rest_results.json` | Table A.2, Table 6, Sec. 6.5 |
| `08_deletion_fidelity.py` | `deletion_fidelity.json`, `deletion_per_instance.npz` | Fig. 2, Table 3 |
| `09_equal_compute_h0.py` | `equal_compute/`, `equal_compute.json` | Table 4 |
| `10_coherence_important.py` | `coherence_important/` | Table 6, Fig. A.1 |
| `11_train_cnn_detector.py` | `cnn_params.npz`, `cnn_results.json` | Table A.3 |
| `12_equal_compute_aopc.py` | `equal_compute_aopc.json` | Table 4 |
| `13_analyze_coherence_important.py` | `coherence_important.json` | Table 6 |
| `14_equal_budget_shap.py` | `equal_shap/` | Table 4 |
| `15_coherence_pruned.py` | `coherence_pruned/` | Table 6, Fig. A.1 |
| `16_retrain_lstm.py` | `retrain/seed<s>/` | Table 7 |
| `17_analyze_tep.py` | `tep_analysis.json`, `aopc_per_instance.npz`, `probe_diag.npz`, `mean_phi.npz` | Tables 3, 5, 7, A.1; Figs. 2-5 |
| `18_cnn_attributions.py` | `cnn_runs.npz` | Table A.3 |
| `19_secom_attributions.py` | `secom/secom_runs.npz` | Table A.4 |
| `20_toy_example.py` | `toy_example.json` | Table 1 |
| `21_uniform_controls.py` | `uniform_controls.json` | Table 4, Sec. 6.2 |
| `22_random_uniform_20runs.py` | `random_uniform_20runs.json` | Table A.1, Fig. 2 |
| `23_secom_deletion_fidelity.py` | `secom/secom_deletion_fidelity.json` | Table A.4 |
| `24_analyze_cnn.py` | `cnn_analysis.json` | Table A.3, Fig. 3 |
| `25_analyze_coherence_pruned.py` | `coherence_pruned.json` | Table 6, Fig. A.1 |
| `26_analyze_retrain.py` | `retrain_results.json` | Table 7 |
| `27_secom_baselines.py` | `secom/secom_baselines.json` | Table A.4 |
| `28_equal_shap_retrain.py` | `equal_shap_retrain_seed<s>.json` | Sec. 6.5 |
| `29_check_proposition1.py` | printed maximum error | Proposition 1, Sec. 2.2 |
| `30_case_deviations.py` | `case_deviations.json` | Sec. 6.6 |
| `31_figures.py` | `fig2_rq1_summary.pdf` (Fig. 2), `fig4_diagnostics.pdf` (Fig. 3), `fig3_temperature.pdf` (Fig. 4), `fig5_case_fault6.pdf` (Fig. 5), `figA1_coherence.pdf` (Fig. A.1) | Figs. 2-5, A.1 |

Figure 3 of the paper is stored as `fig4_diagnostics.pdf` and Figure 4 as `fig3_temperature.pdf`;
the file names match those used in the manuscript source.

## Citation

If you use this code, please cite the paper above. The archived release of this code is available on Zenodo: https://doi.org/10.5281/zenodo.24633210

## Licence

Released under the MIT License; see `LICENSE`.
