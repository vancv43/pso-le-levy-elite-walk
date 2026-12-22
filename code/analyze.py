# /*
#  * The Effect of a Levy-Guided Elite Walk on Particle Swarm Optimization:
#  * Test Functions and Feature Selection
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
"""Statistics of the PSO-LE study. Usage: python analyze.py ../results/final
Reads raw/functions.json and raw/fs_*.json; writes stats.json and supplementary tables in supp/."""
import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, studentized_range, binomtest, t as tdist
from statsmodels.stats.anova import anova_lm

R = sys.argv[1]
os.makedirs(f"{R}/supp", exist_ok=True)
FJ = json.load(open(f"{R}/raw/functions.json"))
A = FJ["runs"]
B, FSCFG = {}, {}
for fn in sorted(glob.glob(f"{R}/raw/fs_*.json")):
    d = json.load(open(fn)); B.update(d["runs"]); FSCFG[os.path.basename(fn)] = d["tuned"]
FUN = ["Sphere", "Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin", "Schwefel", "Yang"]
M8 = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "PSO-base", "PSO-LE"]
DS = ["Wine", "BreastCancer", "Digits"]
out = {"tuned_functions": FJ["tuned"], "tuned_fs": FSCFG}
fams = []                                            # multiplicity table rows


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def a12(x, y):
    """P(X_LE < X_other) + 0.5 P(=) between unpaired draws; > 0.5 favours PSO-LE (minimization)."""
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] < y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))


def sr(x, y):
    d = np.asarray(x) - np.asarray(y)
    return 1.0 if np.all(d == 0) else float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def rbc(x, y):
    """matched-pairs rank-biserial correlation, zeros dropped; > 0 means PSO-LE lower."""
    d = np.asarray(y) - np.asarray(x); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot(fn, x, y, B_=10000):
    g = np.random.default_rng(0); n = len(x); x, y = np.asarray(x), np.asarray(y)
    v = [fn(x[i], y[i]) for i in (g.integers(n, size=n) for _ in range(B_))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def q5(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), sd=float(x.std(ddof=1)), min=float(x.min()), q1=float(np.percentile(x, 25)),
                med=float(np.median(x)), q3=float(np.percentile(x, 75)), max=float(x.max()), succ=float(np.mean(x <= 1e-8)))


E = lambda key: np.array([v["err"] for v in A[key]])
main = lambda f, a: E(f"main|main|{f}|{a}")
# Methods whose runs are identical count once: tuning gave PSO the PSO-base setting, so PSO repeats PSO-base run by run.
PSO_IS_BASE = all(np.array_equal(main(f, "PSO"), main(f, "PSO-base")) for f in FUN)
MD = [a for a in M8 if not (a == "PSO" and PSO_IS_BASE)]


def repeats_main(sn, f):
    """True when a robustness case reproduces the primary runs of both methods (up to rounding), so it is no new evidence:
    Schwefel is never shifted, and rotating Sphere about its optimum leaves every function value unchanged."""
    return all(np.allclose(E(f"main|{sn}|{f}|{a}"), main(f, a), rtol=1e-12, atol=0) for a in ("PSO-LE", "PSO-base"))


def contrast(rows_xy, family, size_label, contrast_name, full=False):
    rows = []
    for prob, x, y in rows_xy:
        r = dict(f=prob, p=sr(x, y), a12=a12(x, y), lower=bool(np.median(x - y) < 0),
                 med_x=float(np.median(x)), med_y=float(np.median(y)))
        if full:
            d = x - y
            r.update(a12_ci=boot(a12, x, y), rbc=rbc(x, y), rbc_ci=boot(rbc, x, y), med_paired=float(np.median(d)),
                     med_paired_ci=boot(lambda a, b: np.median(a - b), x, y), n_lower=int((d < 0).sum()),
                     n_higher=int((d > 0).sum()), n_zero=int((d == 0).sum()))
        rows.append(r)
    for r, q in zip(rows, holm([r["p"] for r in rows])):
        r["p_holm"] = float(q)
        fams.append(["functions", family, len(rows), contrast_name, r["f"], "final error", r["p"], r["p_holm"],
                     "PSO-LE lower" if r["lower"] else "PSO-LE higher"])
    return rows


# ------------------------------------------------------------------ functions
out["desc"] = {f"{f}|{a}": q5(main(f, a)) for f in FUN for a in M8 + ["PSO-LE-fixed", "PSO-LE-gauss", "PSO-base-reflect",
                                                                     "PSO-LE-reflect"]}
out["primary"] = contrast([(f, main(f, "PSO-LE"), main(f, "PSO-base")) for f in FUN],
                          "primary (confirmatory)", 8, "PSO-LE vs PSO-base", full=True)
for ab in ("PSO-LE-fixed", "PSO-LE-gauss"):
    out[ab] = contrast([(f, main(f, "PSO-LE"), main(f, ab)) for f in FUN], f"ablation {ab} (exploratory)", 8,
                       f"PSO-LE vs {ab}")
out["reflect"] = contrast([(f, main(f, "PSO-LE-reflect"), main(f, "PSO-base-reflect")) for f in FUN],
                          "reflection (exploratory)", 8, "PSO-LE-reflect vs PSO-base-reflect")
out["robust"] = {}; out["robust_repeats_main"] = []
for sn in ("shift1", "shift2", "D10", "D50", "rot"):
    fl = [f for f in FUN if f"main|{sn}|{f}|PSO-LE" in A]
    out["robust_repeats_main"] += [[sn, f] for f in fl if repeats_main(sn, f)]
    fl = [f for f in fl if not repeats_main(sn, f)]
    out["robust"][sn] = contrast([(f, E(f"main|{sn}|{f}|PSO-LE"), E(f"main|{sn}|{f}|PSO-base")) for f in fl],
                                 f"robustness {sn} (exploratory)", len(fl), "PSO-LE vs PSO-base", full=True)
eq = contrast([(f, E(f"iter|main|{f}|PSO-LE"), E(f"iter|main|{f}|PSO-base")) for f in FUN],
              "equal swarm updates (exploratory)", 8, "PSO-LE vs PSO-base, 999 updates")
for r in eq:
    r["nfe_LE"] = float(np.mean([v["nfe"] for v in A[f"iter|main|{r['f']}|PSO-LE"]]))
out["equal_updates"] = eq
sec = []
for a in [a for a in MD if a not in ("PSO-base", "PSO-LE")]:
    for f in FUN:
        x, y = main(f, "PSO-LE"), main(f, a)
        sec.append(dict(alg=a, f=f, p=sr(x, y), a12=a12(x, y), lower=bool(np.median(x - y) < 0)))
for r, q in zip(sec, holm([r["p"] for r in sec])):
    r["p_holm"] = float(q)
    fams.append(["functions", "PSO-LE vs other methods (exploratory)", len(sec), f"PSO-LE vs {r['alg']}", r["f"],
                 "final error", r["p"], r["p_holm"], "PSO-LE lower" if r["lower"] else "PSO-LE higher"])
out["secondary"] = sec


def friedman(stat):
    M = np.array([[stat(main(f, a)) for a in MD] for f in FUN])
    rk = np.array([rankdata(r) for r in M])
    ch = friedmanchisquare(*M.T)
    k, n = len(MD), len(FUN)
    cd = studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6 * n))
    return dict(chi2=float(ch.statistic), df=k - 1, p=float(ch.pvalue), ranks=dict(zip(MD, rk.mean(0).tolist())), cd=float(cd))


out["friedman_median"] = friedman(np.median); out["friedman_mean"] = friedman(np.mean)
fams.append(["functions", f"Friedman over {len(MD)} methods (medians)", 1, f"{len(MD)} methods", "8 functions", "median error",
             out["friedman_median"]["p"], out["friedman_median"]["p"], ""])

# factorial: inertia x c x walk, OLS on log10 error with run as block, type-II tests, Holm over functions per term
fac, within = {}, []
for f in FUN:
    rows = []
    for cell in [k for k in A if k.startswith(f"fact|main|{f}|")]:
        w, c, wk = cell.split("|")[3:]
        for r, v in enumerate(A[cell]):
            rows.append(dict(y=np.log10(max(v["err"], 1e-16)), inertia=w, c=c, walk=wk, run=r))
    dfm = pd.DataFrame(rows)
    an = anova_lm(smf.ols("y ~ C(inertia) * C(c) * C(walk) + C(run)", data=dfm).fit(), typ=2)
    fac[f] = {k: float(an.loc[k, "PR(>F)"]) for k in an.index if k not in ("Residual", "C(run)")}
    fac[f]["cell_median"] = {f"{i}-{c}-{w}": float(np.median(10 ** g["y"])) for (i, c, w), g in dfm.groupby(["inertia", "c", "walk"])}
    for w in ("lin", "const"):
        for c in ("2.0", "1.49445"):
            on = dfm[(dfm.inertia == w) & (dfm.c == c) & (dfm.walk == "on")].sort_values("run")["y"].values
            off = dfm[(dfm.inertia == w) & (dfm.c == c) & (dfm.walk == "off")].sort_values("run")["y"].values
            within.append(dict(f=f, base=f"{w}-{c}", p=sr(10 ** on, 10 ** off), lower=bool(np.median(on - off) < 0)))
terms = [k for k in fac[FUN[0]] if k != "cell_median"]
for k in terms:
    for f, q in zip(FUN, holm([fac[f][k] for f in FUN])):
        fac[f][k + "|holm"] = float(q)
        fams.append(["functions", f"factorial term {k} (exploratory)", 8, k, f, "log10 error", fac[f][k], float(q), ""])
for r, q in zip(within, holm([r["p"] for r in within])):
    r["p_holm"] = float(q)
    fams.append(["functions", "walk within each base setting (exploratory)", 32, f"walk on vs off, {r['base']}", r["f"],
                 "final error", r["p"], r["p_holm"], "walk lower" if r["lower"] else "walk higher"])
out["factorial"] = fac; out["walk_within"] = within

# mechanism and evaluation accounting
mech = {}
for f in FUN:
    for a in ("PSO-base", "PSO-LE"):
        L = A[f"main|main|{f}|{a}"]
        g = lambda k: np.array([x[k] for x in L])
        err, pin, eu = g("err"), g("pinned"), g("err_unpinned")
        m = dict(nfe=sorted({int(x["nfe"]) for x in L}), iters=[int(g("iters").min()), int(g("iters").max())],
                 runs_pinned=int((pin > 0).sum()), share_err_from_pinned=float(np.sum(err - eu) / max(np.sum(err), 1e-300)),
                 hit=float(g("hit").sum() / g("coords").sum()))
        if a == "PSO-LE":
            tot = lambda k: np.sum([x[k] for x in L], 0)
            rate = lambda Mx: [float(r[1] / r[0]) if r[0] else None for r in Mx]
            m.update(attempts=float(g("attempts").mean()), accepted=float(g("accepted").mean()),
                     acc_rate_pooled=float(tot("accepted") / tot("attempts")), zero=float(tot("zero") / tot("walk_coords")),
                     zero_bound=float(tot("zero_bound") / max(tot("zero"), 1)), rate_zero=rate(tot("by_zero")),
                     share_trials_zero=float(tot("by_zero")[1][0] / tot("attempts")), rate_tau=rate(tot("by_tau")),
                     rate_stag=rate(tot("by_stag")), step_pre_med=float(np.median([x["step_pre_q"][1] for x in L])),
                     clipped_share=float(tot("clipped") / tot("attempts")))
        mech[f"{f}|{a}"] = m
out["mech"] = mech
for sn in ("main", "shift1", "shift2", "D10", "D50", "rot"):
    for k in [k for k in A if k.startswith(f"main|{sn}|")]:
        D = {"D10": 10, "D50": 50}.get(sn, 30)
        assert all(x["nfe"] == 1000 * D for x in A[k]), k
x0ok = all(len({round(A[f"main|main|{f}|{a}"][r]["x0"], 9) for a in M8}) == 1 for f in FUN for r in range(30))
out["checks"] = dict(nfe_equals_budget=True, common_initial_population=bool(x0ok))
exact = -418.982887272433799807913601398
out["schwefel_ref"] = dict(used=-418.9829, exact=exact, offset_D30=float((-418.9829 - exact) * 30),
                           min_error=float(min(main("Schwefel", a).min() for a in M8)))

# convergence data for the figure: median and IQR of best-so-far error at 100 checkpoints, main set
conv = {}
for f in FUN:
    for a in M8:
        C = np.array([x["curve"] for x in A[f"main|main|{f}|{a}"]])
        conv[f"{f}|{a}"] = dict(med=np.median(C, 0).tolist(), q1=np.percentile(C, 25, 0).tolist(), q3=np.percentile(C, 75, 0).tolist())
json.dump(conv, open(f"{R}/supp/convergence.json", "w"))

# ------------------------------------------------------------------ feature selection
FSM = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE-fixed", "PSO-LE-gauss", "PSO-LE", "Random"]
bysplit = lambda ds, a, key: np.array([np.nanmean([x[key] for x in B[f"{ds}|{a}"] if x["split"] == s]) for s in range(10)])


def nb_t(d, ratio=0.3 / 0.7):
    """Nadeau-Bengio corrected resampled t-test on split-level paired differences."""
    d = np.asarray(d); n = len(d); s2 = d.var(ddof=1); se = np.sqrt((1 / n + ratio) * s2)
    if se == 0:
        return dict(mean=float(d.mean()), p=1.0, ci=[float(d.mean())] * 2)
    tt = d.mean() / se; h = tdist.ppf(0.975, n - 1) * se
    return dict(mean=float(d.mean()), t=float(tt), p=float(2 * tdist.sf(abs(tt), n - 1)),
                ci=[float(d.mean() - h), float(d.mean() + h)])


fs = {}
for ds in DS:
    full = np.array([x["test_acc"] for x in B[f"{ds}|ALL"]]) * 100
    fs[f"{ds}|ALL"] = dict(acc=float(full.mean()), acc_sd=float(full.std(ddof=1)), d=int(B[f"{ds}|ALL"][0]["n_feat"]))
    for a in FSM + ["SFS", "MI"] + (["Exhaustive"] if ds == "Wine" else []):
        L = B[f"{ds}|{a}"]
        g = lambda k: np.array([x[k] for x in L], float)
        acc = g("test_acc") * 100
        r = dict(acc=float(np.nanmean(acc)), acc_sd=float(np.nanstd(acc, ddof=1)), k=float(g("n_feat").mean()),
                 k_sd=float(g("n_feat").std(ddof=1)), cost=float(g("cost").mean()), cost_sd=float(g("cost").std(ddof=1)),
                 sec_med=float(np.median(g("sec"))), unique=float(g("unique_nonempty").mean()),
                 fits=float(g("classifier_fits").mean()), requests=float(g("requests").mean()))
        if f"{ds}|{a}|seqtime" in B:
            st = B[f"{ds}|{a}|seqtime"]; r["seq_sec"] = [float(np.median(st)), float(min(st)), float(max(st))]
        if "attempts" in L[0]:
            r.update(attempts=float(g("attempts").mean()), accepted=float(g("accepted").mean()), iters=float(g("iters").mean()))
        fs[f"{ds}|{a}"] = r
out["fs"] = fs
tests = {}
for other in ("PSO-base", "PSO-LE-fixed", "PSO-LE-gauss", "PSO", "Random"):
    for key, sc in (("cost", 100), ("test_acc", 100)):
        rows = [dict(ds=ds, **nb_t((bysplit(ds, "PSO-LE", key) - bysplit(ds, other, key)) * sc)) for ds in DS]
        for r, q in zip(rows, holm([r["p"] for r in rows])):
            r["p_holm"] = float(q)
            fams.append(["feature selection", f"PSO-LE vs {other}, {key} (exploratory)", 3, f"PSO-LE vs {other}", r["ds"],
                         "CV fitness" if key == "cost" else "test accuracy", r["p"], r["p_holm"],
                         ("PSO-LE better" if (r["mean"] < 0) == (key == "cost") else "PSO-LE worse")
                         + f", mean difference {r['mean']:+.3f} (x100)"])
        tests[f"{key}|{other}"] = rows
out["fs_tests"] = tests
FS9 = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE"]
out["fs_dataset_ranks"] = {key: dict(zip(FS9, np.mean([rankdata([sgn * fs[f"{ds}|{a}"][key] for a in FS9]) for ds in DS], 0).tolist()))
                           for key, sgn in (("cost", 1), ("acc", -1))}
opt = {x["split"]: x["cost"] for x in B["Wine|Exhaustive"]}
hit = {a: [abs(x["cost"] - opt[x["split"]]) <= 1e-12 for x in sorted(B[f"Wine|{a}"], key=lambda x: (x["split"], x["run"]))]
       for a in FSM + ["SFS", "MI"]}
out["wine_opt_hit"] = {a: float(np.mean(v)) for a, v in hit.items()}
le, ba = np.array(hit["PSO-LE"]), np.array(hit["PSO-base"])
n01, n10 = int((le & ~ba).sum()), int((~le & ba).sum())
out["wine_opt_mcnemar"] = dict(le_only=n01, base_only=n10, p=float(binomtest(n01, n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0)

# ------------------------------------------------------------------ supplementary tables
with open(f"{R}/supp/S_multiplicity.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["task", "family", "family_size", "contrast", "problem", "outcome", "p_raw", "p_holm", "direction"])
    w.writerows(fams)
out["n_tests"] = len(fams)
fsum = {}
for r in fams:
    k = (r[0], r[1])
    d = fsum.setdefault(k, dict(task=r[0], family=r[1], size=r[2], n=0, lower=0, higher=0, sig=0, min_holm=1.0))
    d["n"] += 1; d["min_holm"] = min(d["min_holm"], float(r[7]))
    if r[7] < 0.05:
        d["sig"] += 1
        if "lower" in r[8] or "better" in r[8]:
            d["lower"] += 1
        elif "higher" in r[8] or "worse" in r[8]:
            d["higher"] += 1
out["family_summary"] = list(fsum.values())
with open(f"{R}/supp/S_family_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["task", "family", "family_size", "tests", "holm_significant", "walk_or_PSO-LE_better", "walk_or_PSO-LE_worse", "min_p_holm"])
    for d in fsum.values():
        w.writerow([d["task"], d["family"], d["size"], d["n"], d["sig"], d["lower"], d["higher"], d["min_holm"]])
with open(f"{R}/supp/S_function_summary.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "function", "method", "mean", "sd", "median", "worst", "success_rate"])
    for k in A:
        kind, sn, f, a = k.split("|", 3)
        if kind == "main":
            s = q5(E(k)); w.writerow([sn, f, a] + [s[x] for x in ("mean", "sd", "med", "max", "succ")])
with open(f"{R}/supp/S_robustness.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "function", "median_PSO-LE", "median_PSO-base", "A12", "rank_biserial", "p_raw", "p_holm"])
    for sn, rows in out["robust"].items():
        for r in rows:
            w.writerow([sn, r["f"], r["med_x"], r["med_y"], r["a12"], r["rbc"], r["p"], r["p_holm"]])
with open(f"{R}/supp/S_function_runs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["experiment", "set", "function", "method", "run", "seed", "error", "evaluations", "swarm_updates"])
    for k, L in A.items():
        kind, sn, f, a = k.split("|", 3)
        for i, x in enumerate(L):
            w.writerow([kind, sn, f, a, i, 2027 + i, x["err"], x["nfe"], x.get("iters", "")])
with open(f"{R}/supp/S_fs_runs.csv", "w", newline="") as fh:
    w = csv.writer(fh)
    w.writerow(["dataset", "method", "split", "split_seed", "run", "seed", "cv_fitness", "test_acc", "k", "requests",
                "cache_hits", "unique_nonempty", "classifier_fits", "seconds"])
    for k, L in B.items():
        if k.endswith("seqtime") or k.endswith("ALL"):
            continue
        ds, a = k.split("|")
        for x in L:
            w.writerow([ds, a, x["split"], 1000 + x["split"], x["run"], 2027 + x["run"], x["cost"], x["test_acc"],
                        x["n_feat"], x["requests"], x["cache_hits"], x["unique_nonempty"], x["classifier_fits"], x["sec"]])
json.dump(out, open(f"{R}/stats.json", "w"), indent=1, default=float)
for r in out["primary"]:
    print(f"{r['f']:10s} p={r['p']:.3f} holm={r['p_holm']:.3f} A12={r['a12']:.2f} rbc={r['rbc']:.2f} "
          f"lower/higher={r['n_lower']}/{r['n_higher']} med LE {r['med_x']:.3g} base {r['med_y']:.3g}")
print("Friedman", out["friedman_median"]["ranks"], "p", round(out["friedman_median"]["p"], 4), "CD", round(out["friedman_median"]["cd"], 2))
print("checks", out["checks"], "tests", out["n_tests"])
