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
"""Statistics of the study. Usage: python analyze_v3.py ../results  (writes results/final_v3/stats_v3.json)"""
import json, os, sys
import numpy as np
from scipy.stats import wilcoxon, ranksums, friedmanchisquare, rankdata, studentized_range
R = sys.argv[1]
A1 = json.load(open(f"{R}/final/part_a.json")); A2 = json.load(open(f"{R}/final_v2/part_a.json"))
A3 = json.load(open(f"{R}/final_v3/part_a3.json"))
FUN = ["Sphere", "Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin", "Schwefel", "Yang"]
out = {}
# gate: instrumented reruns reproduce the stored earlier runs bit for bit
gate = {}
for f in FUN:
    gate[f] = [A3[f"main|{f}|PSO-base"]["err"] == A1[f"{f}|PSO"]["err"],
               A3[f"main|{f}|PSO-LE"]["err"] == A2[f"{f}|LE-PSO"]["err"],
               A3[f"main|{f}|PSO"]["err"] == A2[f"{f}|PSO"]["err"]]
out["gate"] = gate; print("GATE", all(all(v) for v in gate.values()), gate)
E = {}
for f in FUN:
    for a in ["PSO", "GA", "FA", "GWO", "WOA", "HHO"]:
        E[(f, a)] = np.array((A2 if a == "PSO" else A1)[f"{f}|{a}"]["err"])
    for a in ["PSO-base", "PSO-LE", "PSO-LE-fixed", "PSO-LE-gauss", "PSO-base-reflect", "PSO-LE-reflect"]:
        E[(f, a)] = np.array(A3[f"main|{f}|{a}"]["err"])
def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj
def a12(x, y):   # P(x < y) + .5 P(x = y): probability PSO-LE (x) has lower error than y
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] < y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))
def sr(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.all(d == 0): return 1.0
    return float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)
def hl_ci(x, y, B=10000, seed=0):
    d = np.asarray(x) - np.asarray(y); rng = np.random.default_rng(seed)
    bs = [np.median(d[rng.integers(len(d), size=len(d))]) for _ in range(B)]
    return float(np.median(d)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
def contrast(fam, other, sets=None):
    rows = []
    for f in FUN:
        x, y = E[(f, "PSO-LE")], E[(f, other)]
        p = sr(x, y); prs = float(ranksums(x, y).pvalue)
        md, lo, hi = hl_ci(x, y)
        rows.append(dict(f=f, p=p, p_rs=prs, a12=a12(x, y), med_diff=md, ci=[lo, hi],
                         dir="LE lower" if np.median(x - y) < 0 else ("LE higher" if np.median(x - y) > 0 else "0")))
    adj = holm([r["p"] for r in rows])
    for r, q in zip(rows, adj): r["p_holm"] = float(q)
    return rows
out["primary"] = contrast("primary", "PSO-base")
for ab in ["PSO-LE-fixed", "PSO-LE-gauss"]:
    out[ab] = contrast(ab, ab)
# reflect experiment: PSO-LE-reflect vs PSO-base-reflect, and each vs clip version
def pair(a, b):
    rows = [dict(f=f, p=sr(E[(f, a)], E[(f, b)]), a12=a12(E[(f, a)], E[(f, b)]),
                 dir=float(np.median(E[(f, a)] - E[(f, b)]))) for f in FUN]
    for r, q in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = float(q)
    return rows
out["reflect_LE_vs_base"] = pair("PSO-LE-reflect", "PSO-base-reflect")
out["reflect_vs_clip_LE"] = pair("PSO-LE-reflect", "PSO-LE")
out["reflect_vs_clip_base"] = pair("PSO-base-reflect", "PSO-base")
# secondary exploratory: PSO-LE vs 6 others, Holm over 48
sec = []
for a in ["PSO", "GA", "FA", "GWO", "WOA", "HHO"]:
    for f in FUN:
        x, y = E[(f, "PSO-LE")], E[(f, a)]
        sec.append(dict(alg=a, f=f, p=sr(x, y), a12=a12(x, y), lower=bool(np.median(x - y) < 0)))
for r, q in zip(sec, holm([r["p"] for r in sec])): r["p_holm"] = float(q)
out["secondary"] = sec
# Friedman on median (primary) and mean (sensitivity), Nemenyi CD
ALG8 = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "PSO-base", "PSO-LE"]
for stat, fn in (("median", np.median), ("mean", np.mean)):
    M = np.array([[fn(E[(f, a)]) for a in ALG8] for f in FUN])
    ch = friedmanchisquare(*M.T)
    rk = np.mean([rankdata(r) for r in M], 0)
    k, n = len(ALG8), len(FUN)
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    out[f"friedman_{stat}"] = dict(chi2=float(ch.statistic), df=k - 1, p=float(ch.pvalue), ranks=dict(zip(ALG8, rk.tolist())), cd=float(cd))
# descriptive per cell
desc = {}
for f in FUN:
    for a in ALG8 + ["PSO-LE-fixed", "PSO-LE-gauss", "PSO-base-reflect", "PSO-LE-reflect"]:
        x = E[(f, a)]
        desc[f"{f}|{a}"] = dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), med=float(np.median(x)),
                                q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)), succ=float(np.mean(x <= 1e-8)))
out["desc"] = desc
# diagnostics
diag = {}
for f in FUN:
    for a in ["PSO", "PSO-base", "PSO-LE", "PSO-LE-fixed", "PSO-LE-gauss", "PSO-base-reflect", "PSO-LE-reflect"]:
        d = A3[f"main|{f}|{a}"]
        att = np.array(d["attempts"]); acc = np.array(d["accepted"])
        diag[f"{f}|{a}"] = dict(iters=float(np.mean(d["iters"])), attempts=float(att.mean()), accepted=float(acc.mean()),
            acc_rate=float(acc.sum() / max(att.sum(), 1)), stag_evals=float(np.mean(d["stag_evals"])),
            episodes=float(np.mean(d["episodes"])),
            ep_len=float(np.mean([np.mean(e) if e else 0 for e in d["ep_len"]])),
            hit=float(np.sum(d["hit"]) / np.sum(d["coords"])),
            zero=float(np.sum(d["zero"]) / max(np.sum(d["walk_coords"]), 1)),
            zero_bound=float(np.sum(d["zero_bound"]) / max(np.sum(d["zero"]), 1)),
            div_end=float(d["div_median"][-1]), div_mid=float(d["div_median"][49]), sec=float(np.mean(d["sec"])))
out["diag"] = diag
# robustness sets
rob = {}
for sn in ["main", "shift1", "shift2", "D10", "D50", "rot"]:
    rows = []
    for f in FUN:
        k1, k2 = f"{sn}|{f}|PSO-LE", f"{sn}|{f}|PSO-base"
        if k1 not in A3: continue
        x, y = np.array(A3[k1]["err"]), np.array(A3[k2]["err"])
        rows.append(dict(f=f, p=sr(x, y), a12=a12(x, y), lower=bool(np.median(x - y) < 0)))
    for r, q in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = float(q)
    rob[sn] = rows
out["robust"] = rob
# feature selection
B = {}
for fn in ["part_b3_Wine_BreastCancer.json", "part_b3_Digits.json"]:
    B.update(json.load(open(f"{R}/final_v3/{fn}")))
DS = ["Wine", "BreastCancer", "Digits"]
FSM = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE", "PSO-LE-fixed", "PSO-LE-gauss"]
fs = {}
def bysplit(ds, a, key):
    L = B[f"{ds}|{a}"]; return np.array([np.mean([x[key] for x in L if x["split"] == s]) for s in range(10)])
for ds in DS:
    full = np.array([x["test_acc"] for x in B[f"{ds}|ALL"]])
    fs[f"{ds}|ALL"] = dict(acc=float(full.mean() * 100), acc_sd=float(full.std(ddof=1) * 100), d=B[f"{ds}|ALL"][0]["n_feat"])
    for a in FSM:
        L = B[f"{ds}|{a}"]
        acc = np.array([x["test_acc"] for x in L]) * 100; k = np.array([x["n_feat"] for x in L]); c = np.array([x["cost"] for x in L])
        sm = bysplit(ds, a, "test_acc") * 100
        within = np.mean([np.var([x["test_acc"] * 100 for x in L if x["split"] == s], ddof=1) for s in range(10)])
        between = max(np.var(sm, ddof=1) - within / 5, 0)
        fs[f"{ds}|{a}"] = dict(acc=float(acc.mean()), acc_sd=float(acc.std(ddof=1)), acc_med=float(np.median(acc)),
            acc_iqr=[float(np.percentile(acc, 25)), float(np.percentile(acc, 75))],
            k=float(k.mean()), k_sd=float(k.std(ddof=1)), cost=float(c.mean()), cost_sd=float(c.std(ddof=1)),
            sec=float(np.mean([x["sec"] for x in L])), var_within=float(within), var_between=float(between),
            ci_split=[float(sm.mean() - 2.262 * sm.std(ddof=1) / np.sqrt(10)), float(sm.mean() + 2.262 * sm.std(ddof=1) / np.sqrt(10))],
            attempts=float(np.mean([x.get("attempts", 0) for x in L])), accepted=float(np.mean([x.get("accepted", 0) for x in L])),
            iters=float(np.mean([x.get("iters", 0) for x in L])))
fsc = {}
for key in ["cost", "test_acc"]:
    for other in ["PSO-base", "PSO-LE-fixed", "PSO-LE-gauss", "PSO"]:
        rows = []
        for ds in DS:
            x, y = bysplit(ds, "PSO-LE", key), bysplit(ds, other, key)
            rows.append(dict(ds=ds, p=sr(x, y), md=float(np.median(x - y)) * (1 if key == "cost" else 100)))
        for r, q in zip(rows, holm([r["p"] for r in rows])): r["p_holm"] = float(q)
        fsc[f"{key}|{other}"] = rows
out["fs"] = fs; out["fs_tests"] = fsc
# Friedman over FS (blocks = dataset x split, 30 blocks), on cost and accuracy, 9 published methods
FS9 = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE"]
for key in ["cost", "test_acc"]:
    M = np.array([[bysplit(ds, a, key)[s] for a in FS9] for ds in DS for s in range(10)])
    if key == "test_acc": M = -M
    ch = friedmanchisquare(*M.T); rk = np.mean([rankdata(r) for r in M], 0)
    k, n = 9, 30
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    out[f"fs_friedman_{key}"] = dict(chi2=float(ch.statistic), df=k - 1, p=float(ch.pvalue), ranks=dict(zip(FS9, rk.tolist())), cd=float(cd))
out["tune_b3"] = json.load(open(f"{R}/final_v3/tune_b3.json")); out["env"] = json.load(open(f"{R}/final_v3/env.json"))
json.dump(out, open(f"{R}/final_v3/stats_v3.json", "w"), indent=1)
P = lambda rows, k="f": "  ".join(f"{r[k][:5]}:p={r['p']:.3g}/h={r['p_holm']:.2g}/{r.get('dir', r.get('lower',''))}" for r in rows)
print("PRIMARY", P(out["primary"]))
for r in out["primary"]: print("   ", r["f"], "A12=%.2f" % r["a12"], "HL=%.3g [%.3g,%.3g]" % (r["med_diff"], *r["ci"]), "rs p=%.3g" % r["p_rs"])
for k in ["PSO-LE-fixed", "PSO-LE-gauss", "reflect_LE_vs_base", "reflect_vs_clip_LE", "reflect_vs_clip_base"]: print(k, P(out[k]))
for sn, rows in rob.items(): print("ROB", sn, sum(r["p_holm"] < .05 and r["lower"] for r in rows), "wins", sum(r["p_holm"] < .05 and not r["lower"] for r in rows), "losses /", len(rows), " raw<.05:", sum(r["p"] < .05 for r in rows))
s = out["secondary"]
for a in ["PSO", "GA", "FA", "GWO", "WOA", "HHO"]:
    rr = [r for r in s if r["alg"] == a]
    print("SEC", a, "raw W/L", sum(r["p"] < .05 and r["lower"] for r in rr), sum(r["p"] < .05 and not r["lower"] for r in rr), "holm W/L", sum(r["p_holm"] < .05 and r["lower"] for r in rr), sum(r["p_holm"] < .05 and not r["lower"] for r in rr))
for st in ["median", "mean"]: print("FRIED", st, {k: (round(v, 3) if not isinstance(v, dict) else {a: round(x, 2) for a, x in v.items()}) for k, v in out[f"friedman_{st}"].items()})
for f in FUN:
    print("DIAG", f, {a: (round(diag[f"{f}|{a}"]["acc_rate"], 4), round(diag[f"{f}|{a}"]["hit"], 4), round(diag[f"{f}|{a}"]["zero"], 4), round(diag[f"{f}|{a}"]["zero_bound"], 2), round(diag[f"{f}|{a}"]["iters"]), round(diag[f"{f}|{a}"]["stag_evals"]), round(diag[f"{f}|{a}"]["div_end"], 5)) for a in ["PSO-base", "PSO-LE", "PSO-LE-reflect"]})
for ds in DS:
    for a in ["ALL"] + FSM:
        v = fs[f"{ds}|{a}"]; print("FS", ds, a, {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items() if k in ("acc", "acc_sd", "k", "k_sd", "cost", "sec", "var_within", "var_between", "accepted", "attempts")})
for k, rows in fsc.items(): print("FST", k, [(r["ds"], round(r["p"], 3), round(r["p_holm"], 3), round(r["md"], 4)) for r in rows])
for key in ["cost", "test_acc"]: print("FSFRIED", key, out[f"fs_friedman_{key}"])
