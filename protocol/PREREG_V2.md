# PSO-LE v2 — one bounded round, fixed BEFORE any v2 run (2026-11-24)

One round only; every outcome is reported as observed.

## 1. Fitness change (all feature-selection methods equally)
cost = 0.99 (1 − Acc_CV) + 0.01 |S|/d, Acc_CV now from RepeatedStratifiedKFold(5 folds × 2 repeats,
random_state 42) of 5-NN on the training split. Test split (30%) used only for the final accuracy.

## 2. PSO-LE v2 (design)
Inertia PSO step (same as PSO), then elite walks: the m best personal bests p_(1..m) each try
z_k = p_(k) + L ⊙ (p_r1 − p_r2), L ~ Lévy(β) (Mantegna), r1 ≠ r2 random; greedy: z_k replaces p_(k)
if better (g updated if better). If g has not improved for 10 iterations, 2m walks are used until it improves.

## 3. Equal tuning budget (4 configs each), selected on tuning problems only
- PSO-LE: m ∈ {1, 3} × β ∈ {1.3, 1.5}; base PSO fixed (w 0.9→0.4, c1 = c2 = 2).
- PSO:    w ∈ {linear 0.9→0.4, constant 0.7298} × c1 = c2 ∈ {2.0, 1.49445}.
- Tuning functions (not in the test set, Yang App. A): sum of different powers A.4 (shifted) and
  Michalewicz A.10, D = 30, 30,000 FEs, 10 runs. Criterion: mean rank of mean final f over the 2 functions.
- Tuning datasets (not in the test set): Ionosphere (OpenML id 59) and sklearn make_classification
  (n 600, 40 features, 8 informative, seed 7); 70/30 split, criterion = mean final CV cost (train only), 5 runs.
  No test accuracy is computed during tuning.
- Ties broken by the first config in the list order above.

## 4. Final runs
- Part A: tuned PSO and PSO-LE v2 rerun on the 8 shifted functions, 30 runs, seeds 2027..2056; other
  algorithms reuse v1 results (code and seeds unchanged).
- Part B: ALL 8 methods rerun with the new fitness, 10 runs; PSO and PSO-LE with their tuned configs,
  others with v1 settings.
- Report Mean ± SD, Best and k for every method. Wilcoxon rank-sum α 0.05, Friedman ranks.
- Whatever the result, it is written as observed.
