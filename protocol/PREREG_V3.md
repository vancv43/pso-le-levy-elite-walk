# PSO-LE v3: revision round answering the first review (fixed 2026-11-27, BEFORE any v3 run)

This is one bounded round. Every outcome is reported as observed. The method itself (PSO-LE v2) is NOT changed.
The round adds controls, diagnostics, a leakage-free feature-selection protocol, and corrected statistics.

## 0. What is matched across runs
Every optimizer draws its initial population first, as `rng.uniform(lb, ub, (N, D))`, from `default_rng(2027 + r)`.
Run r therefore starts from the same initial population for every method. PSO-LE and PSO-base also share the random
stream until the first elite walk. The unit of analysis is the run index r. Primary test: Wilcoxon signed-rank
(paired by r, two-sided, scipy exact when possible). The rank-sum test is reported only as a sensitivity check.

## 1. Numerical part (functions; no new runs for the seven published methods)
Existing per-run errors (results/final, results/final_v2) are reused for PSO, GA, FA, GWO, WOA, HHO, PSO-base, PSO-LE.
New runs, 30 runs each, seeds 2027..2056, D = 30, N = 30, 30,000 evaluations:
- PSO-base and PSO-LE re-run with instrumentation. Gate: errors must be bit-identical to the stored runs.
- Tuned PSO re-run with instrumentation (diagnostics only).
- Ablations, each changing ONE factor of PSO-LE:
  (a) PSO-LE-fixed: m walks always (no doubling to 2m on stagnation);
  (b) PSO-LE-gauss: Gaussian step N(0, s^2) per coordinate, s chosen so that median |step| equals the median
      |Mantegna step| at the same beta (computed from 10^6 draws, seed 0);
  (c) reflective bounds (position reflected at the wall, velocity component reversed) applied to BOTH PSO-base
      and PSO-LE as a separate experiment (PSO-base-reflect, PSO-LE-reflect).
- Robustness of the primary contrast (PSO-LE vs PSO-base only): two more shift vectors (seed offsets +1000, +2000),
  D = 10 (10,000 evaluations) and D = 50 (50,000 evaluations), and a rotated D = 30 set (random orthogonal Q,
  seed 77; Schwefel excluded because its optimum is not shifted and rotation can move it outside the box).
Diagnostics per run: completed swarm iterations, elite attempts, accepted elite trials, evaluations spent while
stagnant, number of stagnation episodes and their mean length, boundary-hit rate (share of coordinates clipped or
reflected among evaluated swarm positions and walk trials), share of walk coordinates with |p_a,j - p_b,j| <= 1e-12 (ub-lb)
(zero-difference rate), share of zero-difference coordinates lying on a bound, swarm diversity
(mean distance to centroid / (sqrt(D)(ub-lb))) at the 100 evaluation checkpoints, wall-clock seconds.

## 2. Statistics for the numerical part
- Primary family (confirmatory): PSO-LE vs PSO-base on the 8 functions; signed-rank; Holm over 8.
- Secondary family (exploratory): PSO-LE vs each of the other 6 methods x 8 functions = 48 tests; raw and Holm over 48.
- Ablation family: PSO-LE vs each ablation over 8 functions; Holm within each ablation.
- Friedman test over the 8 methods with blocks = functions, on the median error per function (primary, robust to
  outliers) and on the mean (sensitivity); report chi^2, df, p, plus Nemenyi critical difference (alpha 0.05).
  Ranks: 1 = lowest error, ties get average ranks.
- Per cell: median, IQR, mean, SD, success rate (error <= 1e-8), Vargha-Delaney A12 vs PSO-base, and the
  Hodges-Lehmann median paired difference with a bootstrap 95% CI (10,000 resamples, seed 0).
- Wording: a non-significant result is "no statistically detected difference", never "tie" or "equivalent".

## 3. Feature selection
- Preprocessing inside CV: Pipeline(StandardScaler, KNeighborsClassifier(5)) fitted on each internal training fold.
- Fitness (unchanged formula, same for all selectors): 0.99 (1 - Acc_CV) + 0.01 |S|/d; empty subset cost 1.
  Acc_CV from RepeatedStratifiedKFold(5 folds x 2 repeats, random_state 42) on the outer training part; folds are
  fixed for all fitness calls of all optimizers within one outer split.
- Outer protocol: 10 stratified 70/30 splits (random_state 1000..1009); in each split 5 optimizer runs
  (seeds 2027..2031) per method; test accuracy computed once per run with the pipeline refitted on the outer training part.
- Methods: PSO (tuned), GA, FA, GWO, WOA, HHO, BHHO, PSO-base, PSO-LE, PSO-LE-fixed, PSO-LE-gauss; N = 20,
  1,000 evaluations each.
- Tuning repeated with the new pipeline, same grids and criterion as PREREG_V2 section 3 (Ionosphere + Synth,
  split seed 42, 5 runs, mean final CV cost, no test data). PSO-base = the base settings of PSO-LE (w 0.9->0.4, c = 2).
- Report per method: CV fitness, test accuracy, k (mean, SD, median, IQR), runtime per run.
- Inference unit = outer split (mean over its 5 runs), n = 10, signed-rank paired by split; primary PSO-LE vs PSO-base,
  Holm over 3 datasets; others exploratory. Variance of test accuracy split into between-split and within-split parts.
  "Best" accuracy is descriptive only.

## 4. Not done (stated as limitations)
- Other baselines are not re-tuned; ranks hold for the tested settings only.
- No new search operators and no change to PSO-LE after seeing v3 results.
