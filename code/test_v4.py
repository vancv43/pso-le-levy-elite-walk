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
"""v4 checks: run_pso4 == run_pso3 bit for bit; FS objective counters; budget invariants; reference selectors."""
import numpy as np, si_bench_v4 as V
fs = V.make_functions3(30)
ok = True
for fn in ["Sphere", "Schwefel", "Rastrigin"]:
    f, lb, ub, fstar, o = fs[fn]
    for alg in ["PSO-base", "PSO-LE"]:
        for r in range(2):
            e3 = V.Evaluator(f, 6000); V.run_pso3(e3, lb, ub, 30, 30, np.random.default_rng(2027 + r), **V.CFG_A[alg])
            e4 = V.Evaluator(f, 6000); V.run_pso4(e4, lb, ub, 30, 30, np.random.default_rng(2027 + r), **V.CFG_A[alg])
            same = e3.best == e4.best and e3.curve == e4.curve and e3.stats["attempts"] == e4.stats["attempts"]
            ok &= same and e4.fe == 6000
print("pso4 == pso3:", ok)
# NFE never exceeds budget with a budget that does not divide N
f, lb, ub, fstar, o = fs["Ackley"]
for B in (6001, 6017, 6029):
    e = V.Evaluator(f, B); V.run_pso4(e, lb, ub, 30, 30, np.random.default_rng(1), **V.CFG_A["PSO-LE"]); assert e.fe == B
print("partial final iteration NFE == B: ok")
e = V.Evaluator(f, 40000); V.run_pso4(e, lb, ub, 30, 30, np.random.default_rng(1), **V.CFG_A["PSO-LE"], iter_cap=50)
print("iter cap:", e.stats["iters"], e.fe)
# FS: v4 objective gives the same costs; counters add up
Xtr, Xte, ytr, yte = V.load_raw("Wine", 1000)
o3, o4 = V.FSObjective3(Xtr, ytr), V.FSObjective4(Xtr, ytr)
e3 = V.Evaluator(o3, 200); V.run_pso3(e3, 0, 1, 13, 20, np.random.default_rng(2027), **V.CFG_B4["PSO-LE"])
e4 = V.Evaluator(o4, 200); V.run_pso4(e4, 0, 1, 13, 20, np.random.default_rng(2027), **V.CFG_B4["PSO-LE"])
c = o4.counts(); print("FS same:", e3.best == e4.best, c, "check", c["requests"] == 200, c["classifier_fits"] == 10 * c["unique_nonempty"])
for alg in ["Random", "SFS", "MI"]:
    x = V._one_b4("Wine", 0, alg, 0, budget=1000); print(alg, round(x["cost"], 4), round(x["test_acc"], 4), x["n_feat"], x["requests"], x.get("nfe"))
x = V._one_a4("diag", "Sphere", "PSO-LE", 13); print("diag run13 err %.3g pinned %d err_unpinned %.3g acc %d/%d" % (x["err"], x["pinned"], x["err_unpinned"], x["accepted"], x["attempts"]), x["by_tau"])
