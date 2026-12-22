# PSO-LE final round: analysis plan (fixed 2026-12-01, before any run of code/psole_bench.py)

All experiments are rerun with one consolidated implementation, code/psole_bench.py. PSO-LE itself is unchanged
(the walk, its acceptance rule, the stagnation rule and the tuning grid are the same). Every outcome is reported as
observed; no setting is changed after results are seen.

## 1. Random-number control
Run r: np.random.SeedSequence(2027 + r).spawn(3) -> init, main, walk generators.
- init: the initial population, X0 ~ U(l, u)^(N x D); for feature selection U0 ~ U(0, 1)^(N x d). Shared by all methods.
  BHHO starts at positions 2 U0 - 1 and masks U0 > 0.5, i.e. the same initial subsets as the continuous methods.
- main: every draw of the optimizer (for PSO: r1, r2).
- walk: elite donors a, b and the Levy or Gaussian step of PSO-LE and its ablations.
PSO-base and PSO-LE therefore use identical swarm draws. Tuning runs use seeds 900 + r in the same way.
Verified before running (test_psole.py): PSO-LE with all trials discarded follows PSO-base exactly; with one shared
generator the new code reproduces the earlier implementation bit for bit for every optimizer; NFE == B.

## 2. Equal tuning effort for every optimizer
Four settings per method, published default included, chosen on problems kept out of testing.
- PSO: w {linear 0.9->0.4, 0.7298} x c1 = c2 {2.0, 1.49445}.   PSO-LE: m {1, 3} x beta {1.3, 1.5} on PSO-base settings.
- GA: pc {0.9, 0.7} x eta_c = eta_m {20, 5}.   FA: alpha0 {0.2, 0.5} x gamma {1, 0.1}.   GWO: a0 {2, 1.5, 2.5, 3}.
- WOA: b {1, 0.5, 1.5, 2}.   HHO and BHHO: beta {1.5, 1.3} x Levy scale {0.01, 0.1}.
Functions: sum of different powers (shifted) and Michalewicz, D = 30, 30,000 evaluations, 10 runs; criterion mean
rank of the mean final value (cost 2.4 x 10^6 evaluations per method). Feature selection: Ionosphere and a synthetic
set (training part of split 42), 1,000 requests, 5 runs; criterion mean final CV fitness (40,000 requests per method).
PSO-base is not tuned: it is PSO-LE without the walk. First listed setting wins a tie.

## 3. Experiments (all rerun)
Functions (D = 30, N = 30, 30,000 evaluations, 30 runs): PSO, GA, FA, GWO, WOA, HHO (tuned), PSO-base, PSO-LE,
PSO-LE-fixed, PSO-LE-gauss, PSO-base-reflect, PSO-LE-reflect. Robustness of PSO-LE vs PSO-base: shifts from seeds
3027 and 4027, D = 10 and D = 50 (1000 D evaluations), rotation (Q from seed 77, Schwefel omitted). Equal swarm
updates (999 updates). Factorial 2 x 2 x 2 (inertia x c x walk with the tuned m, beta).
Feature selection (Wine, Breast Cancer, Digits; 10 outer 70/30 splits, seeds 1000..1009; 5 runs; N = 20;
1,000 requests): PSO, GA, FA, GWO, WOA, HHO, BHHO, PSO-base, PSO-LE, PSO-LE-fixed, PSO-LE-gauss, random search;
references SFS, MI filter and exhaustive Wine. Counters for requests, cache hits, unique subsets and classifier fits;
sequential timing on split 0.

## 4. Statistics
Primary family: PSO-LE vs PSO-base on the 8 functions, paired Wilcoxon signed-rank (zero_method 'wilcox',
two-sided), Holm over 8. Effect sizes: Vargha-Delaney A12 = P(X_LE < X_base) + 0.5 P(=) with bootstrap CI over run
pairs, matched-pairs rank-biserial r, median paired difference with bootstrap CI. All other families exploratory,
Holm within each family (ablations, reflection, each robustness set, equal updates, factorial terms, PSO-LE vs each
other method, feature selection). Friedman over the 8 methods on the functions with Nemenyi CD (descriptive ranks also
given). Feature selection: Nadeau-Bengio corrected resampled t-test on split means (n = 10, 0.3/0.7), descriptive mean
ranks over the three datasets. Every test with family, size, raw and Holm p is written to S_multiplicity.csv.

## 5. Correction to the statistics, 2026-12-22 (after the runs; no run was repeated or changed)
A check of the finished analysis found repeated evidence, which is now counted once.
- Tuning gave PSO the PSO-base setting, so the two share every run on the functions. The Friedman test and the family
  "PSO-LE vs other methods" now use the 7 distinct methods instead of 8 (40 tests instead of 48).
- Three robustness cases reproduce the primary runs and were left out: Schwefel for both extra shifts (it is never
  shifted) and Sphere under rotation (rotation about the optimum does not change its values). 36 tests remain of 39.
Holm correction was recomputed within the smaller families. The pairs separated by the Nemenyi critical difference and
every Holm decision on the remaining tests are the same as before. The files before this correction are in release v3.0-final.
