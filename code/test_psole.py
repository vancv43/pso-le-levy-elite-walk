# /*
#  * Improving Particle Swarm Optimization with a Levy-Guided Elite Walk:
#  * A Controlled Comparison with Tuned Swarm Algorithms
#  *
#  * Authors: Chau Van Van (1,2,*), Phayung Meesad (2,*)
#  * (1) Faculty of Information Technology, Posts and Telecommunications Institute of Technology,
#  *     Ho Chi Minh City, Vietnam. E-mail: vancv@ptit.edu.vn
#  * (2) Faculty of Information Technology and Digital Innovation,
#  *     King Mongkut's University of Technology North Bangkok, Bangkok, Thailand.
#  *     E-mail: phayung.m@itd.kmutnb.ac.th
#  * (*) Corresponding author
#  * License: MIT
#  */
"""Correctness checks for psole_bench.py. Usage: python test_psole.py [--legacy]
--legacy also compares with the earlier single-stream implementation, code/si_bench_v4.py of release
v2.0-review2 (copy it next to this file first)."""
import sys
import numpy as np
import psole_bench as S

ok = lambda msg: print("PASS", msg, flush=True)

# 1. functions: optimum value, feasibility, lower bound, rotation
for sn in S.SETS:
    fs, D = S.get_set(sn)
    for n, (f, lb, ub, fstar, o) in fs.items():
        assert np.all((o >= lb) & (o <= ub)), (sn, n)
        assert abs(f(o[None])[0] - fstar) < 4e-4 * D / 30 + 1e-9, (sn, n, f(o[None])[0] - fstar)
        r = np.random.default_rng(1).uniform(lb, ub, (500, D))
        assert np.all(f(r) - fstar >= -1e-3 * D / 30), (sn, n)
Q = S.rot_matrix(30); assert np.allclose(Q @ Q.T, np.eye(30))
ok("optima feasible, f(o) = f*, f >= f* on 500 random points, Q orthogonal, all six sets")

# 2. budget: every method stops at exactly B, also when B is not a multiple of N
f, lb, ub, fstar, o = S.make_functions(30)["Rastrigin"]
cfgs = S.configs({a: S.GRIDS[a][0] for a in S.GRIDS})
for name, (a, p) in cfgs.items():
    if a == "BHHO":
        continue
    rngs = S.streams(5)
    X0 = rngs[0].uniform(lb, ub, (30, 30))
    ev = S.Evaluator(f, 1013)
    S.run_method(ev, lb, ub, X0, rngs, a, p)
    assert ev.fe == 1013, (name, ev.fe)
ok("NFE == B = 1013 for every function method")

# 3. stream separation: PSO-LE with every walk trial discarded follows PSO-base exactly
for fn in ("Sphere", "Schwefel"):
    f, lb, ub, fstar, o = S.make_functions(30)[fn]
    rb, rl = S.streams(2027), S.streams(2027)
    X0b = rb[0].uniform(lb, ub, (30, 30)); X0l = rl[0].uniform(lb, ub, (30, 30))
    assert np.array_equal(X0b, X0l)
    eb, el = S.Evaluator(f, 10 ** 6), S.Evaluator(f, 10 ** 6)
    S.run_pso(eb, lb, ub, X0b, rb[1], rb[2], **S.BASE, iter_cap=200)
    S.run_pso(el, lb, ub, X0l, rl[1], rl[2], **S.BASE, elite_m=3, beta=1.3, iter_cap=200, accept=False)
    assert np.array_equal(eb.stats["X"], el.stats["X"]) and el.stats["attempts"] > 200
ok("walk draws do not shift the swarm stream (200 iterations, trials discarded)")

# 4. common initial population across methods; BHHO starts from the same subsets
X0s = {}
for name in ("PSO", "GA", "HHO", "PSO-LE"):
    rngs = S.streams(2030)
    X0s[name] = rngs[0].uniform(lb, ub, (30, 30))
assert all(np.array_equal(X0s["PSO"], v) for v in X0s.values())
Xtr, Xte, ytr, yte = S.load_raw("Wine", 1000)
obj = S.FSObjective(Xtr, ytr)
U0 = S.streams(2027)[0].random((20, 13))
keys = lambda o: set(o.cache)
oB, oP = S.FSObjective(Xtr, ytr), S.FSObjective(Xtr, ytr)
S.fs_run(oB, "BHHO", S.GRIDS["BHHO"][0], S.streams(2027), budget=20)
S.fs_run(oP, "PSO", S.GRIDS["PSO"][0], S.streams(2027), budget=20)
assert keys(oB) == keys(oP) == {np.packbits(u > 0.5).tobytes() for u in U0}
ev, m = S.fs_run(S.FSObjective(Xtr, ytr), "BHHO", S.GRIDS["BHHO"][0], S.streams(2027))
assert ev.fe == 1000
ok("same initial population for every method; BHHO masks U0 > 0.5 = continuous decoding; FS NFE == 1000")

# 5. leakage-free CV equals sklearn Pipeline; test accuracy equals the pipeline; empty subset
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
obj = S.FSObjective(Xtr, ytr)
mm = np.zeros(13, bool); mm[[0, 3, 6, 9, 12]] = True
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), Xtr[:, mm], ytr, cv=cv).mean()
assert abs(obj.cost_mask(mm) - (0.99 * (1 - acc) + 0.01 * 5 / 13)) < 1e-12
ta = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr[:, mm], ytr).score(Xte[:, mm], yte)
assert abs(S.test_accuracy(Xtr, ytr, Xte, yte, mm) - ta) < 1e-12
assert obj.cost_mask(np.zeros(13, bool)) == 1.0
c = obj.counts(); assert c["requests"] == 2 and c["classifier_fits"] == 10 and c["unique_nonempty"] == 1
ok("fold-local scaling == Pipeline(StandardScaler, 5-NN); counters")

# 6. determinism
a1 = S._one_func("main", "main", "Ackley", "PSO-LE", 3, cfgs, S.GRIDS["PSO-LE"][0])
a2 = S._one_func("main", "main", "Ackley", "PSO-LE", 3, cfgs, S.GRIDS["PSO-LE"][0])
assert a1["err"] == a2["err"] and a1["accepted"] == a2["accepted"]
ok("same seed, same result")
print("gauss sigma", S.gauss_sigma(1.3), S.gauss_sigma(1.5))

# 7. legacy equivalence: one shared generator reproduces the earlier implementation bit for bit
if "--legacy" in sys.argv:
    import si_bench_v4 as L
    fsL = L.make_functions3(30)
    for fn in ("Sphere", "Rastrigin", "Schwefel", "Griewank"):
        f, lb, ub, fstar, o = S.make_functions(30)[fn]
        fL = fsL[fn][0]
        for alg, new, old in [("GA", dict(), dict()), ("FA", dict(), dict()), ("GWO", dict(), dict()),
                              ("WOA", dict(), dict()), ("HHO", dict(), dict())]:
            for r in (0, 1):
                g = np.random.default_rng(2027 + r); ev = S.Evaluator(f, 6000)
                X0 = g.uniform(lb, ub, (30, 30)); S.ALGOS[alg](ev, lb, ub, X0, g)
                e2 = L.Evaluator(fL, 6000); L.ALGOS[alg](e2, lb, ub, 30, 30, np.random.default_rng(2027 + r))
                assert ev.best == e2.best, (fn, alg, r)
        for cfg in (dict(S.BASE), dict(S.BASE, elite_m=1, beta=1.3), dict(S.BASE, elite_m=1, beta=1.3, step="gauss"),
                    dict(S.BASE, elite_m=1, beta=1.3, adaptive=False), dict(S.BASE, elite_m=1, beta=1.3, bound="reflect"),
                    dict(w_mode="const", c=1.49445)):
            for r in (0, 1):
                g = np.random.default_rng(2027 + r); ev = S.Evaluator(f, 30000)
                X0 = g.uniform(lb, ub, (30, 30)); S.run_pso(ev, lb, ub, X0, g, g, **cfg)
                e2 = L.Evaluator(fL, 30000); L.run_pso4(e2, lb, ub, 30, 30, np.random.default_rng(2027 + r), **cfg)
                assert ev.best == e2.best and ev.stats["accepted"] == e2.stats["accepted"], (fn, cfg, r)
    ok("legacy: GA, FA, GWO, WOA, HHO, PSO, PSO-base, PSO-LE and ablations bit-identical with one shared stream")
