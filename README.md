<div align="center">

# PSO-LE: does a Lévy-guided elite walk help PSO?

**The Effect of a Lévy-Guided Elite Walk on Particle Swarm Optimization: Test Functions and Feature Selection**

Chau Van Van<sup>1,2,*</sup>, Phayung Meesad<sup>2,*</sup>

<sup>1</sup> Faculty of Information Technology, Posts and Telecommunications Institute of Technology, Ho Chi Minh City, Vietnam<br>
<sup>2</sup> Faculty of Information Technology and Digital Innovation, King Mongkut's University of Technology North Bangkok, Bangkok, Thailand<br>
<sup>*</sup> Corresponding authors: vancv@ptit.edu.vn, phayung.m@itd.kmutnb.ac.th

IC2IT 2027, under review

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/code%20license-MIT-green) ![Data](https://img.shields.io/badge/data-scikit--learn%20%2F%20UCI-lightgrey)

</div>

**Contents:** [Overview](#overview) · [Method](#method) · [Setup](#experimental-setup) · [Results](#results) · [Reproducing](#reproducing-the-results) · [Layout](#repository-layout) · [Data](#data-and-licenses) · [Citation](#citation)

## Overview

Everything needed to check the paper is here: the single experiment script, the statistics script, unit tests,
the analysis plan written before the runs, every per-run record, the tuning records, the split indices and the
supplementary tables. The study isolates one operator. PSO-LE adds a Lévy-distributed walk on the best personal
bests to an inertia-weight PSO; **PSO-base** is that same optimizer with the walk turned off. All other methods were
tuned with the same effort, so the comparison does not favor PSO-LE through its settings.

1. **Equal tuning.** Each optimizer picked one of four settings on problems that are never used for testing.
2. **Separate random streams.** For run *r*, `SeedSequence(2027 + r)` is split into three generators: one for the
   initial population, shared by every method; one for the optimizer's own draws; one for the walk. PSO-LE and
   PSO-base therefore see identical swarm draws.
3. **Exact budgets and full test accounting.** Every run stops at exactly the evaluation budget, and all 235
   statistical tests are listed with their family and Holm-adjusted p-value.

The earlier rounds of this study, with their code and records, remain available under the tag `v2.0-review2`.
Tag `v3.0-final` holds the same runs before the statistics were corrected on 2026-12-22; the correction is described in
section 5 of `protocol/analysis_plan.md`.

## Method

<div align="center">
<img src="figures/png/fig1_framework.png" width="100%">

**Figure 1.** Study layout: PSO-LE, its controls and the tuned baselines on test functions and feature selection. [PDF](figures/fig1_framework.pdf)
</div>

After every swarm iteration, the *m* best personal bests each get one trial
**z** = **p**<sub>(k)</sub> + **L** ⊙ (**p**<sub>a</sub> − **p**<sub>b</sub>), with **L** a Mantegna Lévy vector and
*a*, *b* two distinct random particles. A trial replaces the personal best only when it is strictly better, and the
particle itself does not move. After 10 iterations without a better global best, 2*m* elites are walked. The code is
`run_pso` in `code/psole_bench.py`; records use the key `PSO-LE`.

## Experimental setup

| Item | Test functions | Feature selection |
|---|---|---|
| Problems | Sphere, Ellipsoid, Rosenbrock, Ackley, Griewank, Rastrigin, Schwefel, Yang; shifted optima | Wine, Breast Cancer, Digits |
| Size | D = 30; robustness at D = 10 and 50, two more shifts, one rotation | 13, 30, 64 features |
| Population, budget | 30 particles, 30,000 evaluations | 20 agents, 1,000 fitness requests |
| Repetitions | 30 runs, seeds 2027–2056 | 10 stratified 70/30 splits, seeds 1000–1009, × 5 runs |
| Objective | error f(x) − f* | 0.99 (1 − CV accuracy of 5-NN) + 0.01 \|S\|/d, scaler refitted in every fold |
| Tuning problems | shifted sum of different powers, Michalewicz | Ionosphere, a 40-feature synthetic set |

Settings chosen by the tuning step (full grids and scores in `results/final/raw/tune_*.json`):

| Method | Chosen setting, functions | Chosen setting, feature selection |
|---|---|---|
| PSO | w_mode = lin, c = 2.0 | w_mode = const, c = 1.49445 |
| PSO-LE | elite_m = 3, beta = 1.5 | elite_m = 3, beta = 1.3 |
| GA | pc = 0.9, eta = 5.0 | pc = 0.7, eta = 5.0 |
| FA | alpha0 = 0.2, gam = 1.0 | alpha0 = 0.5, gam = 1.0 |
| GWO | a0 = 2.5 | a0 = 2.5 |
| WOA | b = 1.0 | b = 1.5 |
| HHO | beta = 1.3, ls = 0.01 | beta = 1.3, ls = 0.1 |
| BHHO | not used | beta = 1.5, ls = 0.01 |

## Results

All numbers below are written by `code/analyze.py` into `results/final/stats.json` and copied here by script.

**Median final error over 30 runs, D = 30.** Mean rank from the Friedman test on medians:
χ² = 24.75, p = 0.0004, Nemenyi CD = 3.18.
PSO and PSO-base share the same setting after tuning, so their runs are identical and count as one method,
shown as PSO-base.

| Function | GA | FA | GWO | WOA | HHO | PSO-base | PSO-LE |
|---|---|---|---|---|---|---|---|
| Sphere | 5.25e-03 | 1.36e-06 | 1.94e+00 | 5.28e-01 | 4.60e-02 | 3.70e-07 | 2.87e-06 |
| Ellipsoid | 6.37e-02 | 1.28e-02 | 1.86e+01 | 1.93e+01 | 3.40e+00 | 7.23e-06 | 3.86e-05 |
| Rosenbrock | 8.77e+01 | 2.81e+01 | 2.71e+02 | 1.70e+02 | 1.37e+02 | 2.73e+01 | 2.68e+01 |
| Ackley | 1.67e+00 | 5.39e-03 | 6.50e+00 | 1.55e+01 | 1.59e+01 | 5.41e-03 | 1.12e-02 |
| Griewank | 9.99e-01 | 7.61e-04 | 4.73e+00 | 3.04e+00 | 9.10e+01 | 1.41e-02 | 2.40e-02 |
| Rastrigin | 1.08e+01 | 4.08e+01 | 5.40e+01 | 1.33e+02 | 5.46e+01 | 5.17e+01 | 5.20e+01 |
| Schwefel | 1.55e+03 | 6.29e+03 | 6.30e+03 | 1.49e+03 | 8.55e-02 | 3.77e+03 | 3.42e+03 |
| Yang | 7.19e-12 | 4.21e-12 | 1.74e-10 | 8.53e-09 | 8.45e-12 | 1.08e-11 | 9.62e-12 |
| Mean rank | 3.25 | 2.38 | 6.12 | 5.75 | 4.88 | 2.62 | 3.00 |

<div align="center">
<img src="figures/png/fig2_convergence.png" width="100%">

**Figure 2.** Median best error against evaluations for every method; the shaded band is the interquartile range of PSO-LE. [PDF](figures/fig2_convergence.pdf)
</div>

**PSO-LE against PSO-base, the confirmatory family.** Paired Wilcoxon signed-rank test, Holm over eight functions;
A12 is the probability that PSO-LE ends lower.

| Function | Median PSO-LE | Median PSO-base | PSO-LE lower / higher | A12 [95% CI] | r_rb | Holm p |
|---|---|---|---|---|---|---|
| Sphere | 2.87e-06 | 3.70e-07 | 4 / 26 | 0.15 [0.06, 0.26] | -0.82 | < 0.001 |
| Ellipsoid | 3.86e-05 | 7.23e-06 | 4 / 26 | 0.17 [0.07, 0.26] | -0.92 | < 0.001 |
| Rosenbrock | 2.68e+01 | 2.73e+01 | 16 / 14 | 0.59 [0.45, 0.73] | 0.20 | 1.000 |
| Ackley | 1.12e-02 | 5.41e-03 | 6 / 24 | 0.29 [0.16, 0.43] | -0.37 | 0.333 |
| Griewank | 2.40e-02 | 1.41e-02 | 11 / 19 | 0.35 [0.21, 0.50] | -0.38 | 0.333 |
| Rastrigin | 5.20e+01 | 5.17e+01 | 13 / 17 | 0.50 [0.39, 0.61] | -0.02 | 1.000 |
| Schwefel | 3.42e+03 | 3.77e+03 | 18 / 12 | 0.67 [0.53, 0.79] | 0.41 | 0.314 |
| Yang | 9.62e-12 | 1.08e-11 | 17 / 13 | 0.52 [0.38, 0.67] | 0.02 | 1.000 |

**All test families.** Each family is Holm-corrected on its own. Every single test is in
`results/final/supp/S_multiplicity.csv`. Three robustness cases repeat the primary runs and are left out: Schwefel for
the two extra shifts, because it is never shifted, and Sphere under rotation, which does not change its values.

| Task | Family | Tests | Holm-significant | PSO-LE or walk better | worse | Smallest Holm p |
|---|---|---|---|---|---|---|
| functions | primary (confirmatory) | 8 | 2 | 0 | 2 | < 0.001 |
| functions | ablation PSO-LE-fixed (exploratory) | 8 | 0 | 0 | 0 | 0.116 |
| functions | ablation PSO-LE-gauss (exploratory) | 8 | 0 | 0 | 0 | 0.148 |
| functions | reflection (exploratory) | 8 | 3 | 1 | 2 | < 0.001 |
| functions | robustness shift1 (exploratory) | 7 | 1 | 0 | 1 | < 0.001 |
| functions | robustness shift2 (exploratory) | 7 | 1 | 0 | 1 | 0.006 |
| functions | robustness D10 (exploratory) | 8 | 3 | 0 | 3 | < 0.001 |
| functions | robustness D50 (exploratory) | 8 | 2 | 1 | 1 | 0.032 |
| functions | robustness rot (exploratory) | 6 | 0 | 0 | 0 | 0.577 |
| functions | equal swarm updates (exploratory) | 8 | 1 | 1 | 0 | < 0.001 |
| functions | PSO-LE vs other methods (exploratory) | 40 | 35 | 26 | 9 | < 0.001 |
| functions | Friedman over 7 methods (medians) | 1 | 1 | 0 | 0 | < 0.001 |
| functions | factorial term C(inertia) (exploratory) | 8 | 7 | 0 | 0 | < 0.001 |
| functions | factorial term C(c) (exploratory) | 8 | 6 | 0 | 0 | < 0.001 |
| functions | factorial term C(walk) (exploratory) | 8 | 3 | 0 | 0 | < 0.001 |
| functions | factorial term C(inertia):C(c) (exploratory) | 8 | 8 | 0 | 0 | < 0.001 |
| functions | factorial term C(inertia):C(walk) (exploratory) | 8 | 2 | 0 | 0 | < 0.001 |
| functions | factorial term C(c):C(walk) (exploratory) | 8 | 2 | 0 | 0 | < 0.001 |
| functions | factorial term C(inertia):C(c):C(walk) (exploratory) | 8 | 1 | 0 | 0 | < 0.001 |
| functions | walk within each base setting (exploratory) | 32 | 7 | 4 | 3 | < 0.001 |
| feature selection | PSO-LE vs PSO-base, cost (exploratory) | 3 | 0 | 0 | 0 | 0.847 |
| feature selection | PSO-LE vs PSO-base, test_acc (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs PSO-LE-fixed, cost (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs PSO-LE-fixed, test_acc (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs PSO-LE-gauss, cost (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs PSO-LE-gauss, test_acc (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs PSO, cost (exploratory) | 3 | 0 | 0 | 0 | 0.292 |
| feature selection | PSO-LE vs PSO, test_acc (exploratory) | 3 | 0 | 0 | 0 | 1.000 |
| feature selection | PSO-LE vs Random, cost (exploratory) | 3 | 2 | 2 | 0 | < 0.001 |
| feature selection | PSO-LE vs Random, test_acc (exploratory) | 3 | 0 | 0 | 0 | 0.342 |

**Feature selection**, mean over 10 splits × 5 runs:

| Dataset | Method | Test accuracy % | Features | Training fitness |
|---|---|---|---|---|
| Wine | PSO | 96.19 ± 2.26 | 7.7 | 0.0186 |
| Wine | GA | 95.56 ± 2.92 | 7.3 | 0.0189 |
| Wine | FA | 95.85 ± 2.84 | 7.5 | 0.0195 |
| Wine | GWO | 96.11 ± 3.16 | 7.0 | 0.0174 |
| Wine | WOA | 95.85 ± 2.26 | 8.2 | 0.0245 |
| Wine | HHO | 95.19 ± 2.99 | 7.3 | 0.0209 |
| Wine | BHHO | 95.81 ± 2.48 | 7.4 | 0.0180 |
| Wine | PSO-base | 95.74 ± 2.78 | 7.5 | 0.0182 |
| Wine | PSO-LE | 95.93 ± 2.85 | 7.4 | 0.0166 |
| BreastCancer | PSO | 95.80 ± 1.34 | 13.8 | 0.0270 |
| BreastCancer | GA | 95.99 ± 1.44 | 14.6 | 0.0295 |
| BreastCancer | FA | 95.91 ± 1.37 | 15.4 | 0.0285 |
| BreastCancer | GWO | 95.93 ± 1.20 | 11.3 | 0.0245 |
| BreastCancer | WOA | 95.84 ± 1.53 | 16.0 | 0.0321 |
| BreastCancer | HHO | 95.75 ± 1.54 | 14.4 | 0.0295 |
| BreastCancer | BHHO | 95.84 ± 1.53 | 14.3 | 0.0293 |
| BreastCancer | PSO-base | 95.77 ± 1.42 | 14.2 | 0.0258 |
| BreastCancer | PSO-LE | 95.93 ± 1.67 | 14.5 | 0.0254 |
| Digits | PSO | 97.34 ± 0.77 | 34.5 | 0.0261 |
| Digits | GA | 97.19 ± 0.80 | 34.7 | 0.0307 |
| Digits | FA | 97.50 ± 0.70 | 38.7 | 0.0288 |
| Digits | GWO | 97.49 ± 0.79 | 27.5 | 0.0231 |
| Digits | WOA | 97.43 ± 0.76 | 50.6 | 0.0340 |
| Digits | HHO | 97.40 ± 0.82 | 45.7 | 0.0308 |
| Digits | BHHO | 97.14 ± 0.78 | 36.5 | 0.0353 |
| Digits | PSO-base | 97.59 ± 0.70 | 35.7 | 0.0251 |
| Digits | PSO-LE | 97.46 ± 0.83 | 34.2 | 0.0246 |

## Reproducing the results

```bash
pip install -r requirements.txt
cd code
python test_psole.py                 # correctness checks: budgets, shared start, walk off = PSO-base, determinism
python analyze.py ../results/final   # rebuilds stats.json and supp/*.csv from the stored runs in a few minutes
bash run_all.sh                      # full rerun of every experiment (many CPU hours)
```

| Script | Purpose |
|---|---|
| `code/psole_bench.py` | all optimizers, test functions, feature-selection wrapper, tuning and experiments |
| `code/analyze.py` | every statistic and supplementary table |
| `code/test_psole.py` | unit and consistency checks |
| `code/run_all.sh` | full rerun in paper order |

The stored runs were produced with Python 3.13, NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.6.1 and joblib 1.6.0
(`results/final/raw/env.json`).

## Repository layout

```
code/                         experiment, statistics and test scripts
protocol/analysis_plan.md     analysis plan, fixed before the final runs; section 5 is a later correction
protocol/earlier_rounds/      plans of the earlier rounds
results/final/raw/            per-run records: functions.json, fs_*.json, tune_*.json, env.json
results/final/stats.json      all statistics
results/final/split_indices.json  train and test indices of the ten outer splits
results/final/supp/           S_multiplicity, S_family_summary, S_function_summary, S_robustness,
                              S_function_runs, S_fs_runs (CSV) and convergence.json
logs/                         run logs
figures/                      Figures 1 and 2 as PDF, PNG copies for this page
```

## Data and licenses

Wine, Breast Cancer Wisconsin (Diagnostic) and Optical Recognition of Handwritten Digits ship with scikit-learn
(originally UCI Machine Learning Repository, CC BY 4.0). Ionosphere (UCI, CC BY 4.0), used only for tuning, is
embedded in `psole_bench.py` with an MD5 check, so no download is needed. The code is released under the MIT License.

## Citation

```bibtex
@inproceedings{chau2027psole,
  title     = {The Effect of a Lévy-Guided Elite Walk on Particle Swarm Optimization: Test Functions and Feature Selection},
  author    = {Chau, Van Van and Meesad, Phayung},
  booktitle = {Proceedings of the International Conference on Computing and Information Technology (IC2IT 2027)},
  publisher = {Springer},
  year      = {2027},
  note      = {Under review}
}
```

## Contact

Chau Van Van, vancv@ptit.edu.vn · Phayung Meesad, phayung.m@itd.kmutnb.ac.th
