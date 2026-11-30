# /*
#  * Adapted Particle Swarm Optimizer Using a Levy-Guided Elite Walk:
#  * A Controlled Comparison with Swarm Algorithms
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
import json, numpy as np, si_bench_v3 as S, time
fs2 = S.make_functions(30); fs3 = S.make_functions3(30)
X = np.random.default_rng(5).uniform(-5, 5, (7, 30))
for n in fs2:
    assert np.array_equal(fs2[n][0](X), fs3[n][0](X)), n
    f, lb, ub, fstar, o = fs3[n]
    x = np.full(30, 420.9687) if n == "Schwefel" else o
    assert np.all((x >= lb) & (x <= ub)) and abs(f(x[None])[0] - fstar) < 1e-3, n
for sn, c in S.SETS_A.items():
    Q = S.rot_matrix(c["D"]) if c.get("rot") else None
    for n, (f, lb, ub, fstar, o) in S.make_functions3(c["D"], c["seed"], Q).items():
        x = np.full(c["D"], 420.9687) if n == "Schwefel" else o
        assert np.all((x >= lb) & (x <= ub)) and abs(f(x[None])[0] - fstar) < 1e-3 * c["D"] / 30 + 1e-9, (sn, n)
        r = np.random.default_rng(1).uniform(lb, ub, (200, c["D"]))
        assert np.all(f(r) - fstar >= -1e-6), (sn, n)
print("functions + shifts + rotation feasible, f* verified")
Q = S.rot_matrix(30); assert np.allclose(Q @ Q.T, np.eye(30))
# instrumented run_pso3 == plain run_pso (same random-number order)
for fn in ["Sphere", "Ellipsoid", "Schwefel", "Rastrigin"]:
    f, lb, ub, fstar = fs2[fn]
    for alg, cfg in [("PSO-base", {}), ("PSO-LE", dict(elite_m=1, beta=1.3)), ("PSO", dict(w_mode="const", c=1.49445))]:
        for r in [0, 1]:
            ev = S.Evaluator(f, 30000); S.run_pso(ev, lb, ub, 30, 30, np.random.default_rng(2027 + r), **cfg)
            assert S._one_a("main", fn, alg, r)["err"] == ev.best - fstar, (fn, alg, r)
print("instrumented PSO == plain PSO, bit-identical")
d = S._one_a("main", "Ellipsoid", "PSO-LE", 0); print({k: v for k, v in d.items() if k not in ("curve", "div")})
for a in S.CFG_A:
    t = time.time(); x = S._one_a("main", "Rastrigin", a, 0); print(a, round(x["err"], 3), x["iters"], x["attempts"], round(time.time() - t, 2), "s")
# leakage-free CV equals sklearn Pipeline
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
Xtr, Xte, ytr, yte = S.load_raw("Wine", 1000); obj = S.FSObjective3(Xtr, ytr)
m = np.zeros(13, bool); m[[0, 3, 6, 9, 12]] = True
cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=42)
acc = cross_val_score(make_pipeline(StandardScaler(), KNeighborsClassifier(5)), Xtr[:, m], ytr, cv=cv).mean()
assert abs(obj.cost_mask(m) - (0.99 * (1 - acc) + 0.01 * 5 / 13)) < 1e-12
ta = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr[:, m], ytr).score(Xte[:, m], yte)
assert abs(S.test_acc3(Xtr, ytr, Xte, yte, m) - ta) < 1e-12
assert obj.cost_mask(np.zeros(13, bool)) == 1.0
print("fold-local scaling == Pipeline(StandardScaler, 5-NN); test acc == pipeline")
print("gauss sigma", S.gauss_sigma(1.3), S.gauss_sigma(1.5))
