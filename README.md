<div align="center">

# PSO-LE: a controlled test of a Lévy-guided elite walk for PSO

**Adapted Particle Swarm Optimizer Using a Lévy-Guided Elite Walk: A Controlled Comparison with Swarm Algorithms**

Chau Van Van<sup>1,2,*</sup>, Phayung Meesad<sup>2,*</sup>

<sup>1</sup> Faculty of Information Technology, Posts and Telecommunications Institute of Technology, Ho Chi Minh City, Vietnam<br>
<sup>2</sup> Faculty of Information Technology and Digital Innovation, King Mongkut's University of Technology North Bangkok, Bangkok, Thailand<br>
<sup>*</sup> Corresponding authors: vancv@ptit.edu.vn, phayung.m@itd.kmutnb.ac.th

IC2IT 2027, under review

![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License: MIT](https://img.shields.io/badge/code%20license-MIT-green) ![Data](https://img.shields.io/badge/data-scikit--learn%20%2F%20OpenML-lightgrey)

</div>

**Contents:** [Overview](#overview) · [Method](#method) · [Setup](#experimental-setup) · [Results](#results) · [Reproducing](#reproducing-the-results) · [Layout](#repository-layout) · [Data](#data-and-licenses) · [Citation](#citation)

## Overview

This repository holds the code, the per-run records and the statistics behind the paper. The study asks one
narrow question: does a Lévy-distributed elite walk add anything to an inertia-weight PSO once every other
setting is held fixed? To answer it, PSO-LE is run next to **PSO-base**, which is the same optimizer with the walk
switched off, and next to two variants that change one part of the walk each. Every method starts run *r* from
the same initial population, so all comparisons are paired by run.

1. **Same-base control.** PSO-base and PSO-LE share the inertia schedule, acceleration coefficients, velocity
   limit and random stream up to the first walk, so any difference comes from the walk.
2. **Ablations and diagnostics.** PSO-LE-fixed never doubles the number of walked elites; PSO-LE-gauss replaces the
   Lévy step with a Gaussian step of equal median length. Each run also records how many walk trials were accepted
   and how often the two personal bests agree in a coordinate.
3. **Leakage-free feature selection.** Scaling is refitted inside every internal fold, the outer test part is used
   once per run, and the inference unit is the outer split.

## Method

<div align="center">
<img src="figures/png/fig1_framework.png" width="100%">

**Figure 1.** Study design: PSO-LE, the controls and the baselines on two task families. [PDF](figures/fig1_framework.pdf)
</div>

After each swarm step, each of the *m* best personal bests **p**<sub>k</sub> receives one trial point
**z** = **p**<sub>k</sub> + **L** ⊙ (**p**<sub>a</sub> − **p**<sub>b</sub>), where **L** is a Mantegna Lévy draw
and *a*, *b* are two random particles. The trial replaces **p**<sub>k</sub> only if it is better. When the best value
has not improved for 10 iterations, 2*m* elites are walked. The walk is implemented in `run_pso` /
`run_pso3` in `code/si_bench_v3.py` (results files use the key `LE-PSO` for PSO-LE in the earlier records).

## Experimental setup

| Item | Test functions | Feature selection |
|---|---|---|
| Problems | Sphere, Ellipsoid, Rosenbrock, Ackley, Griewank, Rastrigin, Schwefel, Yang; shifted optima | Wine, BreastCancer, Digits (scikit-learn) |
| Dimension / features | D = 30 (robustness: D = 10, 50, two other shifts, one rotation) | 13, 30, 64 |
| Population, budget | 30 particles, 30,000 evaluations | 20 agents, 1,000 evaluations |
| Repetitions | 30 runs, seeds 2027–2056 | 10 stratified 70/30 outer splits × 5 runs |
| Objective | error f(x) − f* | 0.99 (1 − CV accuracy of 5-NN) + 0.01 \|S\|/d, 5 × 2 stratified CV on the training part |
| Tuning | PSO and PSO-LE tuned on held-out problems | PSO and PSO-LE tuned on Ionosphere and a synthetic set |
| Tests | paired Wilcoxon signed-rank, Holm per family, Vargha–Delaney A12, Friedman + Nemenyi | same, paired by outer split (n = 10) |

Package versions of the runs: Python 3.13.18, NumPy 2.1.3, SciPy 1.16.3, scikit-learn 1.6.1, joblib 1.6.0.

## Results

All tables below are generated from `results/final_v3/stats_v3.json`.

### Median error on the test functions (D = 30, 30 runs)

| Function | PSO | GA | FA | GWO | WOA | HHO | PSO-base | PSO-LE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sphere | 2.07e-16 | 7.75e-04 | 1.33e-06 | 1.86 | 0.618 | 0.725 | 3.73e-07 | 7.68e-07 |
| Ellipsoid | 9.06e-15 | 9.60e-03 | 0.0163 | 17.3 | 19.6 | 22.9 | 9.21e-06 | 1.30e-05 |
| Rosenbrock | 22.8 | 81.8 | 28.1 | 301 | 164 | 199 | 27.3 | 26.9 |
| Ackley | 1.96 | 0.293 | 5.18e-03 | 6.9 | 15.5 | 15.8 | 8.02e-03 | 0.0123 |
| Griewank | 0.0123 | 0.395 | 6.95e-04 | 5.05 | 3.26 | 94.4 | 0.0125 | 0.0121 |
| Rastrigin | 71.6 | 10.1 | 34.8 | 50.9 | 131 | 52 | 56 | 51.9 |
| Schwefel | 5.06e+03 | 1.83e+03 | 6.45e+03 | 6.39e+03 | 731 | 0.047 | 3.82e+03 | 3.58e+03 |
| Yang | 7.46e-12 | 7.56e-12 | 4.48e-12 | 7.48e-11 | 4.90e-09 | 3.10e-11 | 1.02e-11 | 8.62e-12 |
| Friedman rank, medians | 3.25 | 3.75 | 3.25 | 6.50 | 6.25 | 6.25 | 3.62 | 3.12 |
| Friedman rank, means | 3.75 | 2.62 | 2.25 | 7.12 | 5.75 | 5.75 | 4.38 | 4.38 |

Friedman test on medians: χ² = 21.96, df = 7, p = 0.0026; Nemenyi critical difference = 3.71.

### PSO-LE against PSO-base, the ablations, and walk diagnostics

| Function | p (Wilcoxon) | p (Holm) | A12 | PSO-LE vs PSO-LE-fixed, p (Holm) | PSO-LE vs PSO-LE-gauss, p (Holm) | walk acceptance per trial | zero-difference coordinates | of these on a bound |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sphere | 0.135 | 0.943 | 0.32 | 1.000 | 1.000 | 0.038% | 0.11% | 99.8% |
| Ellipsoid | 0.871 | 1.000 | 0.44 | 1.000 | 1.000 | 0.055% | 0.67% | 100.0% |
| Rosenbrock | 0.612 | 1.000 | 0.55 | 1.000 | 1.000 | 0.095% | 0.34% | 99.9% |
| Ackley | 1.000 | 1.000 | 0.47 | 1.000 | 1.000 | 0.045% | 0.01% | 99.0% |
| Griewank | 0.229 | 1.000 | 0.45 | 1.000 | 1.000 | 0.035% | 0.11% | 99.9% |
| Rastrigin | 0.280 | 1.000 | 0.58 | 1.000 | 1.000 | 0.067% | 0.48% | 99.7% |
| Schwefel | 0.010 | 0.079 | 0.67 | 1.000 | 1.000 | 0.147% | 7.47% | 100.0% |
| Yang | 0.685 | 1.000 | 0.54 | 1.000 | 1.000 | 0.059% | 2.04% | 99.8% |

A12 is the probability that a PSO-LE run ends with a lower error than a PSO-base run.

### Robustness of PSO-LE vs PSO-base (Holm-adjusted p)

| Set | Sphere | Ellipsoid | Rosenbrock | Ackley | Griewank | Rastrigin | Schwefel | Yang |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| D = 30, main shift | 0.943 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.079 | 1.000 |
| D = 30, shift 2 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0.079 | 1.000 |
| D = 30, shift 3 | 0.032 ▼ | 0.105 | 0.460 | 1.000 | 0.764 | 1.000 | 0.070 | 1.000 |
| D = 10 | 0.157 | 1.000 | 1.000 | 0.348 | 1.000 | 1.000 | 1.000 | 1.000 |
| D = 50 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| D = 30, rotated | 0.943 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | – | 1.000 |

▲ PSO-LE lower error, ▼ PSO-LE higher error (Holm p < 0.05). Schwefel is left out of the rotated set.

### Feature selection: test accuracy (mean ± SD over 50 runs) and selected features k

| Method | Wine acc. (%) | Wine k | BreastCancer acc. (%) | BreastCancer k | Digits acc. (%) | Digits k |
|---|---:|---:|---:|---:|---:|---:|
| All features | 97.04 ± 2.17 | 13 | 96.26 ± 1.41 | 30 | 97.30 ± 0.64 | 64 |
| PSO | 96.11 ± 3.00 | 7.2 | 95.57 ± 1.51 | 14.2 | 97.71 ± 0.75 | 33.9 |
| GA | 95.63 ± 2.94 | 7.2 | 95.23 ± 1.63 | 15.0 | 96.61 ± 0.96 | 33.8 |
| FA | 96.33 ± 2.71 | 7.3 | 95.74 ± 1.60 | 15.9 | 97.05 ± 1.07 | 36.1 |
| GWO | 95.70 ± 2.76 | 6.7 | 95.68 ± 1.55 | 11.4 | 97.48 ± 0.92 | 28.7 |
| WOA | 96.15 ± 2.59 | 7.6 | 95.63 ± 1.58 | 14.3 | 97.51 ± 0.70 | 48.0 |
| HHO | 95.59 ± 2.80 | 7.3 | 95.59 ± 1.62 | 15.6 | 97.39 ± 0.78 | 49.1 |
| BHHO | 96.04 ± 2.40 | 7.4 | 95.81 ± 1.73 | 14.1 | 96.97 ± 0.86 | 36.2 |
| PSO-base | 95.96 ± 3.01 | 7.4 | 95.82 ± 1.46 | 14.2 | 97.69 ± 0.82 | 33.8 |
| PSO-LE-fixed | 96.22 ± 2.94 | 7.0 | 95.64 ± 1.38 | 14.5 | 97.61 ± 0.61 | 34.1 |
| PSO-LE-gauss | 96.00 ± 3.18 | 7.2 | 95.71 ± 1.51 | 14.3 | 97.72 ± 0.72 | 34.1 |
| PSO-LE | 96.22 ± 2.99 | 6.9 | 95.56 ± 1.53 | 14.4 | 97.66 ± 0.60 | 33.9 |

Holm-adjusted p of paired Wilcoxon tests over the 10 outer splits:

| Contrast with PSO-LE | Wine | BreastCancer | Digits |
|---|---:|---:|---:|
| PSO-base, CV fitness | 0.967 | 0.967 | 0.967 |
| PSO-LE-fixed, CV fitness | 1.000 | 1.000 | 1.000 |
| PSO-LE-gauss, CV fitness | 1.000 | 1.000 | 1.000 |
| PSO-base, test accuracy | 1.000 | 0.293 | 1.000 |

## Revision analyses (results/final_v4)

The revision reran PSO-base and PSO-LE with extra counters; every error, cost and test accuracy matched the stored
v3 records bit for bit. Every run used exactly 30,000 evaluations, and PSO-LE completed 954-963 swarm updates against
999 for PSO-base. With equal swarm updates, and in a 2 x 2 x 2 factorial of inertia schedule, acceleration setting and
walk, no walk effect survived Holm correction. Feature-selection split-level tests use the corrected resampled
t-test of Nadeau and Bengio and are exploratory. `results/final_v4/supp/S_multiplicity.csv` lists every test with
its family, family size, raw and Holm p. Protocol: `protocol/PREREG_V4.md`.

## Reproducing the results

```bash
pip install -r requirements.txt
cd code
python test_v3.py                   # checks of functions, shifts, rotation and fold-local scaling
python test_v4.py                   # v4 counters reproduce v3 bit for bit; NFE == B; cache counters
python analyze_v3.py ../results     # recomputes results/final_v3/stats_v3.json from the saved runs (seconds)
python analyze_v4.py ../results     # recomputes results/final_v4/stats_v4.json and the supplementary tables
bash run_all.sh                     # full rerun of all experiments (several CPU hours)
```

| Script | Purpose |
|---|---|
| `code/si_bench_v3.py` | optimizers (PSO, PSO-base, PSO-LE and ablations, GA, FA, GWO, WOA, HHO, BHHO), test functions, feature-selection objective, experiment drivers |
| `code/test_v3.py` | correctness checks |
| `code/analyze_v3.py` | all statistics reported in the paper |
| `code/si_bench_v4.py` | v3 code plus counters, equal-update and factorial runs, reference selectors (review round 2) |
| `code/test_v4.py` | checks of the v4 additions |
| `code/analyze_v4.py` | statistics and supplementary tables of the revision |
| `code/run_all.sh` | runs the experiments in paper order |

## Repository layout

```
code/                   experiment, test and analysis scripts
results/final/          per-run errors of the baselines (30 runs per cell)
results/final_v2/       per-run errors of tuned PSO and PSO-LE
results/final_v3/       instrumented reruns, ablations, robustness sets, feature selection, statistics
results/final_v4/raw/   revision reruns: diagnostics, equal swarm updates, factorial, reference selectors
results/final_v4/supp/  supplementary tables S_multiplicity, S_robustness, S_function_quantiles,
                        S_function_runs, S_fs_runs
protocol/               dated analysis protocols PREREG_V2-V4, fixed before the corresponding runs
results/tuning/         tuning grid and chosen settings for the test functions
logs/                   run logs
figures/                Figure 1 (PDF) and a PNG copy for this page
```

## Data and licenses

The feature-selection datasets are loaded by the code and are not stored here: Wine, Breast Cancer Wisconsin
(Diagnostic) and Optical Recognition of Handwritten Digits come with scikit-learn (originally UCI Machine Learning
Repository, CC BY 4.0); Ionosphere, used only for tuning, is fetched from OpenML (data id 59). The code is released
under the MIT License.

## Citation

```bibtex
@inproceedings{chau2027psole,
  title     = {Adapted Particle Swarm Optimizer Using a Lévy-Guided Elite Walk: A Controlled Comparison with Swarm Algorithms},
  author    = {Chau, Van Van and Meesad, Phayung},
  booktitle = {Proceedings of the International Conference on Computing and Information Technology (IC2IT 2027)},
  publisher = {Springer},
  year      = {2027},
  note      = {Under review}
}
```

## Contact

Chau Van Van, vancv@ptit.edu.vn · Phayung Meesad, phayung.m@itd.kmutnb.ac.th
