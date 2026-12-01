# PSO-LE v4: revision round answering the second review
Fixed 2026-11-30, BEFORE any v4 run. One bounded round. PSO-LE itself is NOT changed (v2 design, v3 settings).
Every outcome is reported as observed. Nothing from v3 is removed or re-selected.

## 1. Deterministic instrumented reruns (gate: bit-identical to v3)
run_pso4 = run_pso3 with extra counters only; it draws exactly the same random numbers.
Functions (main set, D = 30, 30 runs): PSO-base and PSO-LE. Gate: errors equal results/final_v3/part_a3.json.
Feature selection (Wine, Breast Cancer, Digits; 10 outer splits x 5 runs): PSO-base and PSO-LE with the v3 tuned
FS settings (beta 1.3, m 3). Gate: cost and test accuracy equal v3 part_b3 records.
Extra logs (review 2.1, 2.6, 2.13, 2.14, 2.15):
- NFE at exit, swarm updates, walk attempts/accepted;
- per walk trial, aggregated per run: acceptance by budget quarter (tau bins), by stagnation flag, by whether the
  trial had at least one zero-difference coordinate, by elite rank; pre-repair step length ||L*(pa-pb)|| and
  post-repair displacement ||z-pk||, both / (sqrt(D)(u-l)); share of trials changed by clipping; relative
  improvement of accepted trials;
- personal-best diversity (mean distance of P to its centroid / (sqrt(D)(u-l))) at 100 checkpoints;
- final best personal best: number of coordinates on a bound ("pinned", |x-bound| <= 1e-12(u-l)), and the error
  after resetting pinned coordinates to the optimum location o_j (error attributable to pinned coordinates);
- FS: requested evaluations, empty-subset requests, cache hits, unique non-empty subsets, classifier fits
  (= unique non-empty subsets x 10 folds), wall-clock seconds (n_jobs = 1 timing rerun of split 0, run 0..4 also).

## 2. Equal swarm-update comparison (review 2.6, secondary)
PSO-base-iter and PSO-LE-iter: both stop after exactly 999 swarm updates; the inertia weight follows the update
count, w = 0.9 - 0.5 k/999; NFE is free and reported. 8 functions, 30 runs, same seeds. Paired signed-rank, Holm over 8.

## 3. Factorial on the functions (review 2.4)
2 x 2 x 2: inertia {linear 0.9->0.4, constant 0.7298} x c {2, 1.49445} x walk {off, on (m 1, beta 1.3)}.
Existing cells are reused (PSO-base, PSO-LE, PSO); five new cells, 8 functions x 30 runs, same seeds.
Analysis per function: OLS on log10(error + 1e-300... floored at 1e-16) with run as block, all main effects and
interactions, type-II F tests; Holm over 8 functions per term. Walk effect within each of the 4 base settings:
paired signed-rank, Holm over 32. Exploratory (not confirmatory).

## 4. Reference feature selectors (review 2.16), training part only, same fitness and folds
- Random search: 1,000 uniform points in [0,1]^d, decoded at 0.5; 5 runs per split, seeds 2027..2031.
- Sequential forward selection (SFS): greedy add, stop when F does not improve or 1,000 requests are used.
- Mutual-information filter: rank features by mutual_info_classif on the standardized training part
  (random_state 0); evaluate the top-k sets for k = 1..d with F; keep the best.
- Exhaustive Wine reference: all 8,191 non-empty subsets per split; reports the global minimum of F and the
  fraction of optimizer runs that reached it.

## 5. Statistics (review 2.2, 2.3, 2.11, 2.12, A4)
- Functions: primary family unchanged (PSO-LE vs PSO-base, 8 tests, Holm). Add per cell min, Q1, median, Q3, max,
  success rate (error <= 1e-8); A12 = P(X_LE < X_base) + 0.5 P(=) between unpaired draws with bootstrap 95% CI
  (resampling run pairs, 10,000, seed 0); paired effect = matched-pairs rank-biserial r with bootstrap CI;
  Hodges-Lehmann/median paired difference with bootstrap CI (as v3).
- Wilcoxon: scipy.stats.wilcoxon, zero_method='wilcox' (zero differences dropped), two-sided, method='auto'.
- Feature selection: split-level inference is treated as exploratory. Add the corrected resampled t-test of
  Nadeau and Bengio (n = 10 splits, n_test/n_train = 0.3/0.7) on split-mean paired differences, with 95% CI.
  Friedman over datasets: descriptive mean ranks over 3 dataset blocks only, no critical-difference inference.
- Ranks shown with three decimals.
- Supplementary tables of every family, raw and Holm p, direction, family size: written to the public repository.

## 6. Not done (limitations)
Other baselines are not re-tuned. Separate random streams for walk and swarm are not introduced, because that
would change PSO-LE runs; pairing stays at the shared initial population and the shared seed.
