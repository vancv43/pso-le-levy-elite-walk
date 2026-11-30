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
"""v4 statistics (PREREG_V4.md). Usage: python3 analyze_v4.py ../results
Writes results/final_v4/stats_v4.json and supplementary CSV tables in results/final_v4/supp/."""
import csv, json, os, sys, glob
import numpy as np
from scipy.stats import wilcoxon, friedmanchisquare, rankdata, t as tdist
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

R = sys.argv[1]
O = f"{R}/final_v4"; os.makedirs(f"{O}/supp", exist_ok=True)
A1 = json.load(open(f"{R}/final/part_a.json")); A2 = json.load(open(f"{R}/final_v2/part_a.json"))
A3 = json.load(open(f"{R}/final_v3/part_a3.json")); S3 = json.load(open(f"{R}/final_v3/stats_v3.json"))
FUN = ["Sphere", "Ellipsoid", "Rosenbrock", "Ackley", "Griewank", "Rastrigin", "Schwefel", "Yang"]
DS = ["Wine", "BreastCancer", "Digits"]
out = {}
rng0 = lambda: np.random.default_rng(0)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, (m - i) * p[j]); adj[j] = min(1, run)
    return adj


def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    return float(((x[:, None] < y[None]).sum() + 0.5 * (x[:, None] == y[None]).sum()) / (len(x) * len(y)))


def sr(x, y):
    d = np.asarray(x) - np.asarray(y)
    if np.all(d == 0):
        return 1.0
    return float(wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def rbc(x, y):
    """matched-pairs rank-biserial correlation, zeros dropped; > 0 means x (PSO-LE) lower."""
    d = np.asarray(y) - np.asarray(x); d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = rankdata(np.abs(d)); return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())


def boot(fn, x, y, B=10000):
    g = rng0(); n = len(x); x, y = np.asarray(x), np.asarray(y)
    v = [fn(x[i], y[i]) for i in (g.integers(n, size=n) for _ in range(B))]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def q5(x):
    x = np.asarray(x); return dict(min=float(x.min()), q1=float(np.percentile(x, 25)), med=float(np.median(x)),
                                   q3=float(np.percentile(x, 75)), max=float(x.max()), mean=float(x.mean()),
                                   succ=float(np.mean(x <= 1e-8)))


# ---------------------------------------------------------------- functions: primary, effect sizes, quantiles
E = lambda f, a: np.array(A3[f"main|{f}|{a}"]["err"])
prim = []
for f in FUN:
    x, y = E(f, "PSO-LE"), E(f, "PSO-base"); d = x - y
    r = dict(f=f, p=sr(x, y), a12=a12(x, y), a12_ci=boot(a12, x, y), rbc=rbc(x, y), rbc_ci=boot(rbc, x, y),
             med_paired=float(np.median(d)), med_paired_ci=boot(lambda a, b: np.median(a - b), x, y),
             n_lower=int((d < 0).sum()), n_higher=int((d > 0).sum()), n_zero=int((d == 0).sum()),
             le=q5(x), base=q5(y))
    prim.append(r)
for r, q in zip(prim, holm([r["p"] for r in prim])):
    r["p_holm"] = float(q)
out["primary"] = prim
# Schwefel reference value precision
exact = -418.982887272433799807913601398
out["schwefel_ref"] = dict(used=-418.9829, exact=exact, offset_D30=float((-418.9829 - exact) * 30),
                           min_error_LE=float(E("Schwefel", "PSO-LE").min()), min_error_base=float(E("Schwefel", "PSO-base").min()))

# ---------------------------------------------------------------- full multiplicity list (v3 families)
fam = []
for r in prim:
    fam.append(["functions", "primary (confirmatory)", 8, f"PSO-LE vs PSO-base", r["f"], "error", r["p"], r["p_holm"]])
for key, lab in (("PSO-LE-fixed", "ablation fixed"), ("PSO-LE-gauss", "ablation Gauss"), ("reflect_LE_vs_base", "reflect: LE vs base"),
                 ("reflect_vs_clip_LE", "LE reflect vs clip"), ("reflect_vs_clip_base", "base reflect vs clip")):
    for r in S3[key]:
        fam.append(["functions", lab + " (exploratory)", 8, lab, r["f"], "error", r["p"], r["p_holm"]])
for r in S3["secondary"]:
    fam.append(["functions", "other methods (exploratory)", 48, f"PSO-LE vs {r['alg']}", r["f"], "error", r["p"], r["p_holm"]])
for sn, rows in S3["robust"].items():
    if sn == "main":
        continue
    for r in rows:
        fam.append(["functions", f"robustness {sn} (exploratory)", len(rows), "PSO-LE vs PSO-base", r["f"], "error", r["p"], r["p_holm"]])
for k, rows in S3["fs_tests"].items():
    key, other = k.split("|")
    for r in rows:
        fam.append(["feature selection", f"{other} {key} (exploratory)", 3, f"PSO-LE vs {other}", r["ds"], key, r["p"], r["p_holm"]])
with open(f"{O}/supp/S_multiplicity.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["task", "family", "family_size", "contrast", "problem", "outcome", "p_raw", "p_holm"]); w.writerows(fam)
out["n_tests"] = len(fam)

# ---------------------------------------------------------------- robustness and quantile tables
with open(f"{O}/supp/S_function_quantiles.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "function", "method", "min", "q1", "median", "q3", "max", "mean", "success_rate"])
    for k, v in A3.items():
        sn, f, a = k.split("|"); s = q5(v["err"])
        w.writerow([sn, f, a] + [s[x] for x in ("min", "q1", "med", "q3", "max", "mean", "succ")])
    for f in FUN:
        for a in ["GA", "FA", "GWO", "WOA", "HHO"]:
            s = q5(A1[f"{f}|{a}"]["err"]); w.writerow(["main", f, a] + [s[x] for x in ("min", "q1", "med", "q3", "max", "mean", "succ")])
with open(f"{O}/supp/S_robustness.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "function", "median_LE", "median_base", "A12", "rank_biserial", "p_raw", "p_holm"])
    for sn in ["shift1", "shift2", "D10", "D50", "rot"]:
        for r in S3["robust"][sn]:
            x, y = np.array(A3[f"{sn}|{r['f']}|PSO-LE"]["err"]), np.array(A3[f"{sn}|{r['f']}|PSO-base"]["err"])
            w.writerow([sn, r["f"], np.median(x), np.median(y), a12(x, y), rbc(x, y), r["p"], r["p_holm"]])
with open(f"{O}/supp/S_function_runs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["set", "function", "method", "run", "seed", "error"])
    for k, v in A3.items():
        sn, f, a = k.split("|")
        for i, e in enumerate(v["err"]):
            w.writerow([sn, f, a, i, 2027 + i, e])

# ---------------------------------------------------------------- feature selection (v3): corrected resampled t, dataset ranks
B = {}
for fn in ["part_b3_Wine_BreastCancer.json", "part_b3_Digits.json"]:
    B.update(json.load(open(f"{R}/final_v3/{fn}")))
bysplit = lambda ds, a, key, BB=B: np.array([np.mean([x[key] for x in BB[f"{ds}|{a}"] if x["split"] == s]) for s in range(10)])


def nb_t(d, ratio=0.3 / 0.7):
    d = np.asarray(d); n = len(d); s2 = d.var(ddof=1)
    se = np.sqrt((1 / n + ratio) * s2)
    if se == 0:
        return dict(mean=float(d.mean()), p=1.0, ci=[float(d.mean())] * 2)
    tt = d.mean() / se; p = 2 * tdist.sf(abs(tt), n - 1); h = tdist.ppf(0.975, n - 1) * se
    return dict(mean=float(d.mean()), t=float(tt), p=float(p), ci=[float(d.mean() - h), float(d.mean() + h)])


nb = {}
for key, sc in (("test_acc", 100), ("cost", 100)):
    for ds in DS:
        d = (bysplit(ds, "PSO-LE", key) - bysplit(ds, "PSO-base", key)) * sc
        nb[f"{ds}|{key}"] = nb_t(d)
out["fs_nadeau_bengio"] = nb
FS9 = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE"]
dr = {}
for key in ("cost", "test_acc"):
    M = np.array([[np.mean([x[key] for x in B[f"{ds}|{a}"]]) for a in FS9] for ds in DS])
    if key == "test_acc":
        M = -M
    dr[key] = dict(zip(FS9, np.mean([rankdata(r) for r in M], 0).tolist()))
out["fs_dataset_ranks"] = dr
with open(f"{O}/supp/S_fs_runs.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["dataset", "method", "split", "split_seed", "run", "seed", "cv_fitness", "test_acc", "k"])
    for k, L in B.items():
        ds, a = k.split("|")
        for x in L:
            w.writerow([ds, a, x["split"], 1000 + x["split"], x["run"], 2027 + x["run"], x.get("cost", ""), x["test_acc"], x["n_feat"]])

# ---------------------------------------------------------------- tuning record
ta = json.load(open(f"{R}/tuning/tune_a.json")); tb = json.load(open(f"{R}/final_v3/tune_b3.json"))
out["tuning"] = dict(functions=ta, features=tb,
                     cost_functions=dict(configs=4, problems=2, runs=10, evals_per_run=30000, total_per_method=4 * 2 * 10 * 30000),
                     cost_features=dict(configs=4, problems=2, runs=5, requests_per_run=1000, total_per_method=4 * 2 * 5 * 1000))

# ---------------------------------------------------------------- v4 runs (if present)
v4 = sorted(glob.glob(f"{R}/final_v4/raw/part_*4*.json"))
if v4:
    A4 = json.load(open(glob.glob(f"{R}/final_v4/raw/part_a4.json")[0]))
    gate = {f: [[x["err"] for x in A4[f"diag|{f}|{a}"]] == A3[f"main|{f}|{a}"]["err"] for a in ("PSO-base", "PSO-LE")] for f in FUN}
    out["gate_a4"] = gate
    # NFE / swarm updates / mechanism
    mech = {}
    for f in FUN:
        for a in ("PSO-base", "PSO-LE"):
            L = A4[f"diag|{f}|{a}"]; err = np.array([x["err"] for x in L]); pin = np.array([x["pinned"] for x in L])
            eu = np.array([x["err_unpinned"] for x in L])
            m = dict(nfe=sorted({x["nfe"] for x in L}), iters=[int(min(x["iters"] for x in L)), int(max(x["iters"] for x in L))],
                     runs_pinned=int((pin > 0).sum()), pinned_mean=float(pin.mean()),
                     share_err_from_pinned=float(np.sum(err - eu) / max(np.sum(err), 1e-300)),
                     med_err_pinned=float(np.median(err[pin > 0])) if (pin > 0).any() else None,
                     med_err_unpinned_runs=float(np.median(err[pin == 0])) if (pin == 0).any() else None,
                     pdiv_mid=float(np.median([x["pdiv"][49] for x in L])), pdiv_end=float(np.median([x["pdiv"][-1] for x in L])))
            if a == "PSO-LE":
                tot = lambda key: np.sum([x[key] for x in L], 0)
                bt, bz, bs, br = tot("by_tau"), tot("by_zero"), tot("by_stag"), tot("by_rank")
                rate = lambda M: [float(r[1] / r[0]) if r[0] else None for r in M]
                m.update(attempts=float(np.mean([x["attempts"] for x in L])), accepted=float(np.mean([x["accepted"] for x in L])),
                         acc_rate_pooled=float(tot("accepted") / tot("attempts")),
                         acc_rate_run_mean=float(np.mean([x["accepted"] / x["attempts"] for x in L])),
                         by_tau=bt.tolist(), rate_tau=rate(bt), by_zero=bz.tolist(), rate_zero=rate(bz), by_stag=bs.tolist(),
                         rate_stag=rate(bs), by_rank=br.tolist(),
                         step_pre_med=float(np.median([x["step_pre_q"][1] for x in L])),
                         step_post_med=float(np.median([x["step_post_q"][1] for x in L])),
                         clipped_share=float(tot("clipped") / tot("attempts")),
                         clipped_acc=int(tot("clipped_acc")),
                         rel_imp_med=float(np.median(sum((x["rel_imp"] for x in L), []))) if tot("accepted") else None)
            mech[f"{f}|{a}"] = m
    out["mech"] = mech
    # equal swarm updates
    it = []
    for f in FUN:
        x = np.array([v["err"] for v in A4[f"iter|{f}|PSO-LE-iter"]]); y = np.array([v["err"] for v in A4[f"iter|{f}|PSO-base-iter"]])
        it.append(dict(f=f, med_LE=float(np.median(x)), med_base=float(np.median(y)), p=sr(x, y), a12=a12(x, y),
                       nfe_LE=float(np.mean([v["nfe"] for v in A4[f"iter|{f}|PSO-LE-iter"]])),
                       nfe_base=float(np.mean([v["nfe"] for v in A4[f"iter|{f}|PSO-base-iter"]])), lower=bool(np.median(x - y) < 0)))
    for r, q in zip(it, holm([r["p"] for r in it])):
        r["p_holm"] = float(q)
    out["equal_updates"] = it
    # factorial
    cells = {"lin-2.0-off": lambda f: E(f, "PSO-base"), "lin-2.0-on": lambda f: E(f, "PSO-LE"), "const-1.49445-off": lambda f: E(f, "PSO")}
    fac, walk_within = {}, []
    for f in FUN:
        rows = []
        for cell in ["lin-2.0-off", "lin-2.0-on", "const-1.49445-off", "lin-1.49445-off", "const-2.0-off", "lin-1.49445-on",
                     "const-2.0-on", "const-1.49445-on"]:
            e = cells[cell](f) if cell in cells else np.array([v["err"] for v in A4[f"fact|{f}|{cell}"]])
            wv, cv, wk = cell.split("-")
            for r, v in enumerate(e):
                rows.append(dict(y=np.log10(max(v, 1e-16)), inertia=wv, c=cv, walk=wk, run=r))
        import pandas as pd
        dfm = pd.DataFrame(rows)
        md = smf.ols("y ~ C(inertia) * C(c) * C(walk) + C(run)", data=dfm).fit()
        an = anova_lm(md, typ=2)
        fac[f] = {k: float(an.loc[k, "PR(>F)"]) for k in an.index if k not in ("Residual", "C(run)")}
        fac[f]["cell_median"] = {k: float(10 ** g["y"].median()) for k, g in dfm.groupby(["inertia", "c", "walk"]).__iter__()} if False else \
            {f"{i}-{c}-{w}": float(np.median(10 ** g["y"])) for (i, c, w), g in dfm.groupby(["inertia", "c", "walk"])}
        for wv in ("lin", "const"):
            for cv in ("2.0", "1.49445"):
                off = dfm[(dfm.inertia == wv) & (dfm.c == cv) & (dfm.walk == "off")].sort_values("run")["y"].values
                on = dfm[(dfm.inertia == wv) & (dfm.c == cv) & (dfm.walk == "on")].sort_values("run")["y"].values
                walk_within.append(dict(f=f, base=f"{wv}-{cv}", p=sr(10 ** on, 10 ** off), lower=bool(np.median(on - off) < 0)))
    terms = [k for k in fac[FUN[0]] if k != "cell_median"]
    for k in terms:
        adj = holm([fac[f][k] for f in FUN])
        for f, q in zip(FUN, adj):
            fac[f][k + "|holm"] = float(q)
    for r, q in zip(walk_within, holm([r["p"] for r in walk_within])):
        r["p_holm"] = float(q)
    out["factorial"] = fac; out["walk_within"] = walk_within
    # feature selection v4
    B4 = {}
    for fn in glob.glob(f"{R}/final_v4/raw/part_b4_*.json"):
        B4.update(json.load(open(fn)))
    gb = {}
    for ds in DS:
        for a in ("PSO-base", "PSO-LE"):
            if f"{ds}|{a}" in B4:
                key = lambda x: (x["split"], x["run"])
                n4 = sorted(B4[f"{ds}|{a}"], key=key); n3 = sorted(B[f"{ds}|{a}"], key=key)
                gb[f"{ds}|{a}"] = all(x["cost"] == y["cost"] and x["test_acc"] == y["test_acc"] for x, y in zip(n4, n3)) and len(n4) == len(n3)
    out["gate_b4"] = gb
    cache, ref = {}, {}
    for ds in DS:
        for a in ("PSO-base", "PSO-LE", "Random", "SFS", "MI", "Exhaustive"):
            if f"{ds}|{a}" not in B4:
                continue
            L = B4[f"{ds}|{a}"]
            g = lambda k: [x[k] for x in L]
            cache[f"{ds}|{a}"] = dict(requests=float(np.mean(g("requests"))), hits=float(np.mean(g("cache_hits"))),
                                      empty=float(np.mean(g("empty_requests"))), unique=float(np.mean(g("unique_nonempty"))),
                                      fits=float(np.mean(g("classifier_fits"))), sec_med=float(np.median(g("sec"))),
                                      sec_iqr=[float(np.percentile(g("sec"), 25)), float(np.percentile(g("sec"), 75))])
            if f"{ds}|{a}|seqtime" in B4:
                st = B4[f"{ds}|{a}|seqtime"]; cache[f"{ds}|{a}"]["seq_sec"] = [float(np.median(st)), float(min(st)), float(max(st))]
            acc = np.array(g("test_acc")) * 100
            ref[f"{ds}|{a}"] = dict(cost=float(np.mean(g("cost"))), acc=float(np.nanmean(acc)), acc_sd=float(np.nanstd(acc, ddof=1)),
                                    k=float(np.mean(g("n_feat"))), k_sd=float(np.std(g("n_feat"), ddof=1)),
                                    nfe=float(np.mean([x.get("nfe", x["requests"]) for x in L])))
        if f"{ds}|Exhaustive" in B4:
            opt = {x["split"]: x["cost"] for x in B4[f"{ds}|Exhaustive"]}
            hit = {}
            for a in ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE"]:
                hit[a] = float(np.mean([abs(x["cost"] - opt[x["split"]]) <= 1e-12 for x in B[f"{ds}|{a}"]]))
            for a in ("Random", "SFS", "MI"):
                hit[a] = float(np.mean([abs(x["cost"] - opt[x["split"]]) <= 1e-12 for x in B4[f"{ds}|{a}"]]))
            ref[f"{ds}|opt_hit"] = hit
            ref[f"{ds}|opt"] = dict(cost=float(np.mean(list(opt.values()))), n_opt=[x["n_opt"] for x in B4[f"{ds}|Exhaustive"]])
    out["fs_cache"] = cache; out["fs_ref"] = ref
    for ds in DS:
        for a in ("Random", "SFS", "MI"):
            if f"{ds}|{a}" in B4:
                x = bysplit(ds, "PSO-LE", "test_acc"); y = bysplit(ds, a, "test_acc", B4)
                ref[f"{ds}|{a}"]["nb_acc_LE_minus"] = nb_t((x - y) * 100)
                ref[f"{ds}|{a}"]["nb_cost_LE_minus"] = nb_t((bysplit(ds, "PSO-LE", "cost") - bysplit(ds, a, "cost", B4)) * 100)

json.dump(out, open(f"{O}/stats_v4.json", "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k in ("schwefel_ref", "fs_nadeau_bengio", "fs_dataset_ranks", "n_tests", "gate_a4", "gate_b4")}, indent=0, default=float)[:3000])
for r in prim:
    print(f"{r['f']:10s} p={r['p']:.3f} h={r['p_holm']:.3f} A12={r['a12']:.2f} [{r['a12_ci'][0]:.2f},{r['a12_ci'][1]:.2f}] rbc={r['rbc']:.2f} [{r['rbc_ci'][0]:.2f},{r['rbc_ci'][1]:.2f}] "
          f"lower/higher/0={r['n_lower']}/{r['n_higher']}/{r['n_zero']} LEmax={r['le']['max']:.3g} basemax={r['base']['max']:.3g} succ {r['le']['succ']:.2f}/{r['base']['succ']:.2f}")
