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
"""Controlled comparison of PSO-LE with PSO-base, one-factor ablations and swarm baselines.

Part A: eight test functions from Yang (2010), Appendix A, D = 30, shifted so that no
        optimum lies at the centre of the box (removes centre bias of GWO/WOA/HHO).
Part B: wrapper feature selection with 5-NN on three small built-in sklearn datasets.

Algorithms (all minimise; every schedule written as t/T in the source papers uses
tau = evaluations used / budget, so methods that spend extra evaluations per iteration
do not get extra iterations):
  PSO   Shi & Eberhart inertia PSO, w 0.9 -> 0.4, c1 = c2 = 2, vmax = 0.2 (ub - lb)
  GA    real-coded GA: binary tournament, SBX (eta 20, pc 0.9), polynomial mutation
        (eta 20, pm 1/D), one elite
  FA    Yang's firefly algorithm (beta0 1, beta_min 0.2, gamma 1, alpha 0.2 -> alpha*1e-4/0.9)
  GWO   Mirjalili et al. (2014), archived alpha/beta/delta, a 2 -> 0
  WOA   Mirjalili & Lewis (2016), reference WOA.m update rules, b = 1
  HHO   Heidari et al. (2019), greedy dives Y then Z, Levy 0.01 factor
  BHHO  (feature selection only) positions in [-1, 1], V-shaped flip |tanh(x)|
  PSO-LE (ours) = PSO above + a Levy-guided elite walk after each swarm step: each of the
        m best personal bests p_k gets one trial z = p_k + L * (p_a - p_b), L ~ Mantegna
        Levy(beta), kept only if f(z) < f(p_k); 2m elites are walked after 10 stalled
        iterations. PSO-base = the same PSO without the walk. Results keys "LE-PSO" = PSO-LE.
"""
import argparse
import json
import os
import time
from math import gamma, pi, sin

import numpy as np

# ===================================================================== evaluator
class Evaluator:
    """Counts evaluations, never exceeds the budget, tracks the best-so-far curve."""

    def __init__(self, fobj, budget, n_ckpt=100):
        self.fobj, self.budget = fobj, int(budget)
        self.fe, self.best, self.best_x = 0, np.inf, None
        self.ckpt = np.linspace(budget / n_ckpt, budget, n_ckpt).round().astype(int)
        self.curve, self._k = [], 0

    @property
    def tau(self):
        return min(1.0, self.fe / self.budget)

    @property
    def done(self):
        return self.fe >= self.budget

    def __call__(self, X):
        X = np.atleast_2d(X)
        n = min(len(X), self.budget - self.fe)
        f = np.full(len(X), np.inf)
        if n <= 0:
            return f
        f[:n] = self.fobj(X[:n])
        for i in range(n):
            self.fe += 1
            if f[i] < self.best:
                self.best, self.best_x = float(f[i]), X[i].copy()
            while self._k < len(self.ckpt) and self.fe >= self.ckpt[self._k]:
                self.curve.append(self.best)
                self._k += 1
        return f


def levy(shape, rng, beta=1.5):
    """Mantegna's algorithm (no scale factor)."""
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) /
             (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, shape)
    v = rng.normal(0, 1, shape)
    return u / (np.abs(v) ** (1 / beta) + 1e-300)


# ==================================================================== algorithms
def run_pso(ev, lb, ub, D, N, rng, w_mode="lin", c=2.0, elite_m=0, beta=1.5, stag_lim=10):
    """Inertia PSO; elite_m > 0 adds the PSO-LE elite walks."""
    X = rng.uniform(lb, ub, (N, D))
    vmax = 0.2 * (ub - lb)
    V = np.zeros((N, D))
    F = ev(X)
    P, FP = X.copy(), F.copy()
    g = int(np.argmin(FP)); FG = FP[g]
    stag = 0
    while not ev.done:
        w = 0.9 - 0.5 * ev.tau if w_mode == "lin" else 0.7298
        G = P[int(np.argmin(FP))]
        r1, r2 = rng.random((N, D)), rng.random((N, D))
        V = np.clip(w * V + c * r1 * (P - X) + c * r2 * (G - X), -vmax, vmax)
        X = np.clip(X + V, lb, ub)
        F = ev(X)
        imp = F < FP
        P[imp], FP[imp] = X[imp], F[imp]
        if elite_m > 0:                                   # Levy-guided elite walks (ours)
            m = elite_m * (2 if stag >= stag_lim else 1)
            for k in np.argsort(FP)[:m]:
                if ev.done:
                    break
                a, b = rng.choice(N, 2, replace=False)
                z = np.clip(P[k] + levy(D, rng, beta) * (P[a] - P[b]), lb, ub)
                fz = ev(z)[0]
                if fz < FP[k]:
                    P[k], FP[k] = z, fz
        fg = FP.min()
        stag = 0 if fg < FG else stag + 1
        FG = min(FG, fg)
    return ev


PSO_GRID = [dict(w_mode="lin", c=2.0), dict(w_mode="lin", c=1.49445),
            dict(w_mode="const", c=2.0), dict(w_mode="const", c=1.49445)]
LE_GRID = [dict(elite_m=1, beta=1.3), dict(elite_m=1, beta=1.5),
           dict(elite_m=3, beta=1.3), dict(elite_m=3, beta=1.5)]
CFG = {"PSO": PSO_GRID[0], "LE-PSO": LE_GRID[1]}    # overwritten by the tuning stage


def run_pso_cfg(ev, lb, ub, D, N, rng):
    return run_pso(ev, lb, ub, D, N, rng, **CFG["PSO"])


def run_lepso(ev, lb, ub, D, N, rng):
    return run_pso(ev, lb, ub, D, N, rng, **CFG["LE-PSO"])


def run_ga(ev, lb, ub, D, N, rng, pc=0.9, eta_c=20.0, eta_m=20.0):
    pm = 1.0 / D
    X = rng.uniform(lb, ub, (N, D))
    F = ev(X)
    while not ev.done:
        def tour():
            i, j = rng.integers(N, size=2)
            return i if F[i] < F[j] else j
        kids = []
        while len(kids) < N - 1:
            p1, p2 = X[tour()].copy(), X[tour()].copy()
            if rng.random() < pc:                         # SBX
                u = rng.random(D)
                bq = np.where(u <= 0.5, (2 * u) ** (1 / (eta_c + 1)),
                              (1 / (2 * (1 - u))) ** (1 / (eta_c + 1)))
                swap = rng.random(D) < 0.5                # per-variable crossover
                c1 = 0.5 * ((1 + bq) * p1 + (1 - bq) * p2)
                c2 = 0.5 * ((1 - bq) * p1 + (1 + bq) * p2)
                p1, p2 = np.where(swap, c1, p1), np.where(swap, c2, p2)
            for c in (p1, p2):                            # polynomial mutation
                m = rng.random(D) < pm
                u = rng.random(D)
                dq = np.where(u < 0.5, (2 * u) ** (1 / (eta_m + 1)) - 1,
                              1 - (2 * (1 - u)) ** (1 / (eta_m + 1)))
                c[m] = c[m] + dq[m] * (ub - lb)
                kids.append(np.clip(c, lb, ub))
        kids = np.array(kids[:N - 1])
        fk = ev(kids)
        e = int(np.argmin(F))
        X = np.vstack([X[e], kids]); F = np.concatenate([[F[e]], fk])
    return ev


def run_fa(ev, lb, ub, D, N, rng, alpha0=0.2, beta0=1.0, beta_min=0.2, gam=1.0):
    X = rng.uniform(lb, ub, (N, D))
    F = ev(X)
    scale = ub - lb
    while not ev.done:
        alpha = alpha0 * (1e-4 / 0.9) ** ev.tau
        order = np.argsort(F); X, F = X[order], F[order]
        Xo = X.copy()
        Xn = X.copy()
        for i in range(N):
            for j in range(N):
                if F[j] < F[i]:
                    r2 = np.sum((Xn[i] - Xo[j]) ** 2)
                    beta = (beta0 - beta_min) * np.exp(-gam * r2) + beta_min
                    Xn[i] = Xn[i] * (1 - beta) + Xo[j] * beta + alpha * (rng.random(D) - 0.5) * scale
        X = np.clip(Xn, lb, ub)
        F = ev(X)
    return ev


def run_gwo(ev, lb, ub, D, N, rng):
    X = rng.uniform(lb, ub, (N, D))
    F = ev(X)
    o = np.argsort(F)[:3]
    L, FL = X[o].copy(), F[o].copy()                   # archived alpha, beta, delta
    while not ev.done:
        a = 2.0 * (1 - ev.tau)
        Xs = np.zeros((N, D))
        for k in range(3):
            A = 2 * a * rng.random((N, D)) - a
            C = 2 * rng.random((N, D))
            Xs += L[k] - A * np.abs(C * L[k] - X)
        X = np.clip(Xs / 3, lb, ub)
        F = ev(X)
        allX = np.vstack([L, X]); allF = np.concatenate([FL, F])
        o = np.argsort(allF)[:3]
        L, FL = allX[o].copy(), allF[o].copy()
    return ev


def run_woa(ev, lb, ub, D, N, rng, b=1.0):
    X = rng.uniform(lb, ub, (N, D))
    F = ev(X)
    g = int(np.argmin(F)); Ld, FLd = X[g].copy(), F[g]
    while not ev.done:
        a = 2.0 * (1 - ev.tau)
        a2 = -1.0 - ev.tau
        for i in range(N):                     # in-place update, as in WOA.m
            r1, r2 = rng.random(), rng.random()
            A, C = 2 * a * r1 - a, 2 * r2
            l = (a2 - 1) * rng.random() + 1
            p = rng.random()
            for j in range(D):
                if p < 0.5:
                    if abs(A) >= 1:            # random whale drawn per dimension
                        xr = X[rng.integers(N), j]
                        X[i, j] = xr - A * abs(C * xr - X[i, j])
                    else:
                        X[i, j] = Ld[j] - A * abs(C * Ld[j] - X[i, j])
                else:
                    X[i, j] = abs(Ld[j] - X[i, j]) * np.exp(b * l) * np.cos(2 * pi * l) + Ld[j]
        X = np.clip(X, lb, ub)
        F = ev(X)
        g = int(np.argmin(F))
        if F[g] < FLd:
            Ld, FLd = X[g].copy(), F[g]
    return ev


def run_hho(ev, lb, ub, D, N, rng, beta=1.5):
    X = rng.uniform(lb, ub, (N, D))
    F = ev(X)
    g = int(np.argmin(F)); R, FR = X[g].copy(), F[g]
    while not ev.done:
        for i in range(N):                     # rabbit R fixed during the sweep, as in HHO.m
            if ev.done:
                break
            Xm = X.mean(0)                     # mean(X) of the current, partly updated swarm
            E = 2 * (2 * rng.random() - 1) * (1 - ev.tau)
            J = 2 * (1 - rng.random())
            if abs(E) >= 1:                                    # exploration
                if rng.random() >= 0.5:
                    xr = X[rng.integers(N)]
                    c = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    c = (R - Xm) - rng.random() * ((ub - lb) * rng.random() + lb)
                X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
            else:
                r = rng.random()
                if r >= 0.5 and abs(E) >= 0.5:                 # soft besiege
                    c = (R - X[i]) - E * np.abs(J * R - X[i])
                    X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
                elif r >= 0.5:                                 # hard besiege
                    c = R - E * np.abs(R - X[i])
                    X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
                else:                                          # progressive rapid dives
                    base = X[i] if abs(E) >= 0.5 else Xm
                    y = np.clip(R - E * np.abs(J * R - base), lb, ub)
                    fy = ev(y)[0]
                    if fy < F[i]:
                        X[i], F[i] = y, fy
                    elif not ev.done:
                        z = np.clip(y + rng.random(D) * 0.01 * levy(D, rng, beta), lb, ub)
                        fz = ev(z)[0]
                        if fz < F[i]:
                            X[i], F[i] = z, fz
        g = int(np.argmin(F))                  # rabbit update once per iteration
        if F[g] < FR:
            R, FR = X[g].copy(), F[g]
    return ev


ALGOS = {"PSO": run_pso_cfg, "GA": run_ga, "FA": run_fa, "GWO": run_gwo,
         "WOA": run_woa, "HHO": run_hho, "LE-PSO": run_lepso}

# ================================================================= test functions
def _shift(D, ub, seed):
    return np.random.default_rng(seed).uniform(-0.4 * ub, 0.4 * ub, D)


def make_functions(D=30, seed=2027):
    """Yang (2010) Appendix A. Returns name -> (f(X batch), lb, ub, f_star)."""
    fs = {}
    i_w = np.arange(1, D + 1)

    def add(name, core, lb, ub, fstar, shift=True, k=0):
        o = _shift(D, ub, seed + k) if shift else np.zeros(D)
        fs[name] = (lambda X, c=core, o=o: c(X - o), lb, ub, fstar)

    add("Sphere", lambda Z: np.sum(Z ** 2, 1), -5.12, 5.12, 0.0, k=1)
    add("Ellipsoid", lambda Z: np.sum(i_w * Z ** 2, 1), -5.12, 5.12, 0.0, k=2)
    add("Rosenbrock", lambda Z: np.sum((Z[:, :-1]) ** 2 + 100 * ((Z[:, 1:] + 1) - (Z[:, :-1] + 1) ** 2) ** 2, 1),
        -5.0, 5.0, 0.0, k=3)                       # Rosenbrock in z + 1 coordinates: optimum at x = o
    add("Ackley", lambda Z: -20 * np.exp(-0.2 * np.sqrt(np.mean(Z ** 2, 1)))
        - np.exp(np.mean(np.cos(2 * pi * Z), 1)) + 20 + np.e, -32.768, 32.768, 0.0, k=4)
    add("Griewank", lambda Z: np.sum(Z ** 2, 1) / 4000 - np.prod(np.cos(Z / np.sqrt(i_w)), 1) + 1,
        -600.0, 600.0, 0.0, k=5)
    add("Rastrigin", lambda Z: 10 * D + np.sum(Z ** 2 - 10 * np.cos(2 * pi * Z), 1), -5.12, 5.12, 0.0, k=6)
    add("Schwefel", lambda Z: -np.sum(Z * np.sin(np.sqrt(np.abs(Z))), 1), -500.0, 500.0,
        -418.9829 * D, shift=False)                # optimum already off-centre (420.97,...)
    add("Yang", lambda Z: np.sum(np.abs(Z), 1) * np.exp(-np.sum(np.sin(Z ** 2), 1)),
        -2 * pi, 2 * pi, 0.0, k=8)
    return fs


def make_tuning_functions(D=30, seed=2027):
    """Yang (2010) App. A functions NOT in the test set: A.4 sum of different powers (shifted), A.10 Michalewicz."""
    o = _shift(D, 1.0, seed + 20)
    ex = np.arange(2, D + 2)
    i_w = np.arange(1, D + 1)
    return {"SumPowers": (lambda X: np.sum(np.abs(X - o) ** ex, 1), -1.0, 1.0, 0.0),
            "Michalewicz": (lambda X: -np.sum(np.sin(X) * np.sin(i_w * X ** 2 / pi) ** 20, 1), 0.0, pi, 0.0)}


# ============================================================== feature selection
def load_fs_data(name, seed=42):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    if name == "Ionosphere":                          # tuning only (needs internet; no fallback)
        X, y = datasets.fetch_openml(data_id=59, return_X_y=True, as_frame=False, parser="liac-arff")
        X = X.astype(float)
    elif name == "Synth":                             # tuning only
        X, y = datasets.make_classification(n_samples=600, n_features=40, n_informative=8, random_state=7)
    else:
        X, y = {"BreastCancer": datasets.load_breast_cancer, "Wine": datasets.load_wine,
                "Digits": datasets.load_digits}[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=seed)
    sc = StandardScaler().fit(Xtr)
    return sc.transform(Xtr), sc.transform(Xte), ytr, yte


class FSObjective:
    """cost = 0.99 * (1 - repeated 5x2 CV accuracy of 5-NN on train) + 0.01 * |S| / d."""

    def __init__(self, Xtr, ytr, seed=42):
        from sklearn.model_selection import RepeatedStratifiedKFold
        self.X, self.y, self.d = Xtr, ytr, Xtr.shape[1]
        self.folds = list(RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed).split(Xtr, ytr))
        self.cache = {}

    def cost_mask(self, m):
        key = np.packbits(m).tobytes()
        if key in self.cache:
            return self.cache[key]
        if m.sum() == 0:
            c = 1.0
        else:
            from sklearn.neighbors import KNeighborsClassifier
            Xs = self.X[:, m]
            acc = np.mean([KNeighborsClassifier(5).fit(Xs[a], self.y[a]).score(Xs[b], self.y[b])
                           for a, b in self.folds])
            c = 0.99 * (1 - acc) + 0.01 * m.sum() / self.d
        self.cache[key] = c
        return c

    def __call__(self, X):                      # continuous positions in [0, 1]
        return np.array([self.cost_mask(x > 0.5) for x in X])


def run_bhho_fs(obj, budget, N, rng, beta=1.5):
    """BHHO: positions in [-1, 1]; each candidate flips the hawk's current bits with prob |tanh(x)|."""
    d = obj.d
    lb, ub = -1.0, 1.0
    X = rng.uniform(lb, ub, (N, d))
    M = rng.random((N, d)) < 0.5
    ev = Evaluator(lambda Ms: np.array([obj.cost_mask(m) for m in Ms]), budget)
    F = ev(M)
    flip = lambda x, m: np.where(rng.random(d) < np.abs(np.tanh(x)), ~m, m)
    g = int(np.argmin(F)); R, MR, FR = X[g].copy(), M[g].copy(), F[g]
    while not ev.done:
        for i in range(N):
            if ev.done:
                break
            Xm = X.mean(0)
            E = 2 * (2 * rng.random() - 1) * (1 - ev.tau)
            J = 2 * (1 - rng.random())
            dive = False
            if abs(E) >= 1:
                if rng.random() >= 0.5:
                    xr = X[rng.integers(N)]
                    c = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    c = (R - Xm) - rng.random() * ((ub - lb) * rng.random() + lb)
            else:
                r = rng.random()
                if r >= 0.5 and abs(E) >= 0.5:
                    c = (R - X[i]) - E * np.abs(J * R - X[i])
                elif r >= 0.5:
                    c = R - E * np.abs(R - X[i])
                else:
                    dive = True
                    base = X[i] if abs(E) >= 0.5 else Xm
                    c = R - E * np.abs(J * R - base)
            c = np.clip(c, lb, ub)
            mc = flip(c, M[i]); fc = ev(mc[None])[0]
            if not dive or fc < F[i]:
                X[i], M[i], F[i] = c, mc, fc
            elif not ev.done:
                z = np.clip(c + rng.random(d) * 0.01 * levy(d, rng, beta), lb, ub)
                mz = flip(z, M[i]); fz = ev(mz[None])[0]
                if fz < F[i]:
                    X[i], M[i], F[i] = z, mz, fz
        g = int(np.argmin(F))
        if F[g] < FR:
            R, MR, FR = X[g].copy(), M[g].copy(), F[g]
    ev.best_mask = ev.best_x
    return ev


# ========================================================================= drivers
def part_a(out, runs, D, N, budget, algos):
    fs = make_functions(D)
    res = {}
    for fname, (f, lb, ub, fstar) in fs.items():
        for an in algos:
            errs, curves, t0 = [], [], time.time()
            for r in range(runs):
                rng = np.random.default_rng(2027 + r)
                ev = Evaluator(f, budget)
                ALGOS[an](ev, lb, ub, D, N, rng)
                assert ev.fe == budget, (an, ev.fe)
                errs.append(ev.best - fstar)
                curves.append(np.array(ev.curve) - fstar)
            res[f"{fname}|{an}"] = {"err": errs, "curve_median": np.median(curves, 0).tolist(),
                                    "sec": time.time() - t0}
            print(f"A {fname:10s} {an:7s} mean {np.mean(errs):.3e} sd {np.std(errs):.2e} "
                  f"({time.time() - t0:.1f}s)", flush=True)
    json.dump(res, open(os.path.join(out, "part_a.json"), "w"))


def part_b(out, runs, N, budget, algos, with_bhho=True):
    from sklearn.neighbors import KNeighborsClassifier
    res = {}
    for ds in ["Wine", "BreastCancer", "Digits"]:
        Xtr, Xte, ytr, yte = load_fs_data(ds)
        full = KNeighborsClassifier(5).fit(Xtr, ytr).score(Xte, yte)
        res[f"{ds}|ALL"] = {"test_acc": [full], "n_feat": [Xtr.shape[1]], "d": Xtr.shape[1]}
        for an in algos + (["BHHO"] if with_bhho else []):
            accs, nf, costs, curves, t0 = [], [], [], [], time.time()
            for r in range(runs):
                rng = np.random.default_rng(2027 + r)
                obj = FSObjective(Xtr, ytr)
                if an == "BHHO":
                    ev = run_bhho_fs(obj, budget, N, rng)
                    m = ev.best_mask.astype(bool)
                else:
                    ev = Evaluator(obj, budget)
                    ALGOS[an](ev, 0.0, 1.0, obj.d, N, rng)
                    m = ev.best_x > 0.5
                assert ev.fe == budget
                acc = KNeighborsClassifier(5).fit(Xtr[:, m], ytr).score(Xte[:, m], yte)
                accs.append(acc); nf.append(int(m.sum())); costs.append(ev.best)
                curves.append(ev.curve)
            res[f"{ds}|{an}"] = {"test_acc": accs, "n_feat": nf, "cost": costs, "d": Xtr.shape[1],
                                 "curve_median": np.median(curves, 0).tolist(), "sec": time.time() - t0}
            print(f"B {ds:12s} {an:7s} acc {np.mean(accs):.4f} nf {np.mean(nf):.1f} "
                  f"cost {np.mean(costs):.4f} ({time.time() - t0:.1f}s)", flush=True)
    json.dump(res, open(os.path.join(out, "part_b.json"), "w"))


def tune_a(out, runs=10, D=30, N=30, budget=30000):
    fs = make_tuning_functions(D)
    res = {}
    for an, grid in (("PSO", PSO_GRID), ("LE-PSO", LE_GRID)):
        means = np.zeros((len(grid), len(fs)))
        for gi, cfg in enumerate(grid):
            for fi, (fn, (f, lb, ub, _)) in enumerate(fs.items()):
                vals = []
                for r in range(runs):
                    ev = Evaluator(f, budget)
                    run_pso(ev, lb, ub, D, N, np.random.default_rng(900 + r), **cfg)
                    vals.append(ev.best)
                means[gi, fi] = np.mean(vals)
        from scipy.stats import rankdata
        rank = np.mean([rankdata(means[:, j]) for j in range(len(fs))], 0)
        best = int(np.argmin(rank))                    # argmin returns the first on ties
        res[an] = {"grid": grid, "means": means.tolist(), "mean_rank": rank.tolist(), "chosen": best}
        print("TUNE-A", an, [round(x, 2) for x in rank], "->", grid[best], flush=True)
    json.dump(res, open(os.path.join(out, "tune_a.json"), "w"), indent=1)
    return {an: res[an]["grid"][res[an]["chosen"]] for an in res}


def tune_b(out, runs=5, N=20, budget=1000):
    res = {}
    for an, grid in (("PSO", PSO_GRID), ("LE-PSO", LE_GRID)):
        means = np.zeros((len(grid), 2))
        for di, ds in enumerate(["Ionosphere", "Synth"]):
            Xtr, _, ytr, _ = load_fs_data(ds)         # test split never touched
            for gi, cfg in enumerate(grid):
                vals = []
                for r in range(runs):
                    obj = FSObjective(Xtr, ytr)
                    ev = Evaluator(obj, budget)
                    run_pso(ev, 0.0, 1.0, obj.d, N, np.random.default_rng(900 + r), **cfg)
                    vals.append(ev.best)
                means[gi, di] = np.mean(vals)
        score = means.mean(1)
        best = int(np.argmin(score))
        res[an] = {"grid": grid, "mean_cost": means.tolist(), "score": score.tolist(), "chosen": best}
        print("TUNE-B", an, [round(x, 4) for x in score], "->", grid[best], flush=True)
    json.dump(res, open(os.path.join(out, "tune_b.json"), "w"), indent=1)
    return {an: res[an]["grid"][res[an]["chosen"]] for an in res}



# =====================================================================================
# Study runs: instrumented PSO / PSO-LE, one-factor ablations, robustness sets,
# leakage-free feature selection with repeated outer splits. Code above is unchanged.
# =====================================================================================
import platform
from joblib import Parallel, delayed

_GSIG = {}


def gauss_sigma(beta):
    """s such that median |N(0, s^2)| equals the median |Mantegna step| (10^6 draws, seed 0)."""
    if beta not in _GSIG:
        med = np.median(np.abs(levy(1_000_000, np.random.default_rng(0), beta)))
        _GSIG[beta] = float(med / 0.6744897501960817)           # median |N(0,1)| = 0.67449
    return _GSIG[beta]


def _bound(Y, lb, ub, mode, V=None):
    """Return (bounded Y, hit mask, V). clip = project; reflect = mirror at the wall, reverse velocity."""
    hit = (Y < lb) | (Y > ub)
    if mode == "clip":
        return np.clip(Y, lb, ub), hit, V
    Y = np.where(Y > ub, 2 * ub - Y, Y)
    Y = np.where(Y < lb, 2 * lb - Y, Y)
    if V is not None:
        V = np.where(hit, -V, V)
    return np.clip(Y, lb, ub), hit, V


def run_pso3(ev, lb, ub, D, N, rng, w_mode="lin", c=2.0, elite_m=0, beta=1.5, stag_lim=10,
             step="levy", adaptive=True, bound="clip"):
    """Same algorithm and random-number order as run_pso in the default setting; adds counters.
    Option step='gauss', adaptive=False and bound='reflect' are the one-factor ablations."""
    X = rng.uniform(lb, ub, (N, D))
    vmax = 0.2 * (ub - lb)
    V = np.zeros((N, D))
    F = ev(X)
    P, FP = X.copy(), F.copy()
    FG = FP.min()
    stag = 0
    tol = 1e-12 * (ub - lb)
    st = dict(iters=0, attempts=0, accepted=0, stag_evals=0, episodes=0, ep_len=[], hit=0, coords=0,
              zero=0, zero_bound=0, walk_coords=0, div=[])
    ep = 0
    while not ev.done:
        fe0 = ev.fe
        stalled = stag >= stag_lim
        w = 0.9 - 0.5 * ev.tau if w_mode == "lin" else 0.7298
        G = P[int(np.argmin(FP))]
        r1, r2 = rng.random((N, D)), rng.random((N, D))
        V = np.clip(w * V + c * r1 * (P - X) + c * r2 * (G - X), -vmax, vmax)
        X, hit, V = _bound(X + V, lb, ub, bound, V)
        F = ev(X)
        n = ev.fe - fe0
        st["hit"] += int(hit[:n].sum()); st["coords"] += n * D
        imp = F < FP
        P[imp], FP[imp] = X[imp], F[imp]
        if elite_m > 0:
            m = elite_m * (2 if (adaptive and stalled) else 1)
            for k in np.argsort(FP)[:m]:
                if ev.done:
                    break
                a, b = rng.choice(N, 2, replace=False)
                L = levy(D, rng, beta) if step == "levy" else rng.normal(0.0, gauss_sigma(beta), D)
                diff = P[a] - P[b]
                zd = np.abs(diff) <= tol
                st["zero"] += int(zd.sum()); st["walk_coords"] += D
                st["zero_bound"] += int((zd & ((P[a] <= lb) | (P[a] >= ub))).sum())
                z, hz, _ = _bound(P[k] + L * diff, lb, ub, bound)
                fz = ev(z)[0]
                st["attempts"] += 1; st["hit"] += int(hz.sum()); st["coords"] += D
                if fz < FP[k]:
                    P[k], FP[k] = z, fz
                    st["accepted"] += 1
        if stalled:
            st["stag_evals"] += ev.fe - fe0
        fg = FP.min()
        if fg < FG:
            if stag >= stag_lim:
                st["ep_len"].append(ep)
            stag, ep = 0, 0
        else:
            stag += 1
            if stag == stag_lim:
                st["episodes"] += 1; ep = 0
            if stag >= stag_lim:
                ep += 1
        FG = min(FG, fg)
        st["iters"] += 1
        st["div"].append((ev.fe, float(np.mean(np.linalg.norm(X - X.mean(0), axis=1)) / (np.sqrt(D) * (ub - lb)))))
    if stag >= stag_lim:
        st["ep_len"].append(ep)                     # episode still open at the end of the budget
    ev.stats = st
    return ev


# configurations: functions use the tuning result in results/tuning/tune_a.json
BASE = dict(w_mode="lin", c=2.0)
CFG_A = {"PSO": dict(w_mode="const", c=1.49445),
         "PSO-base": dict(BASE),
         "PSO-LE": dict(BASE, elite_m=1, beta=1.3),
         "PSO-LE-fixed": dict(BASE, elite_m=1, beta=1.3, adaptive=False),
         "PSO-LE-gauss": dict(BASE, elite_m=1, beta=1.3, step="gauss"),
         "PSO-base-reflect": dict(BASE, bound="reflect"),
         "PSO-LE-reflect": dict(BASE, elite_m=1, beta=1.3, bound="reflect")}


def make_functions3(D=30, seed=2027, Q=None):
    """Same definitions as make_functions; optional rotation z = Q (x - o). Schwefel dropped when rotated."""
    fs = {}
    i_w = np.arange(1, D + 1)
    cores = {
        "Sphere": (lambda Z: np.sum(Z ** 2, 1), -5.12, 5.12, 0.0, 1),
        "Ellipsoid": (lambda Z: np.sum(i_w * Z ** 2, 1), -5.12, 5.12, 0.0, 2),
        "Rosenbrock": (lambda Z: np.sum((Z[:, :-1]) ** 2 + 100 * ((Z[:, 1:] + 1) - (Z[:, :-1] + 1) ** 2) ** 2, 1),
                       -5.0, 5.0, 0.0, 3),
        "Ackley": (lambda Z: -20 * np.exp(-0.2 * np.sqrt(np.mean(Z ** 2, 1)))
                   - np.exp(np.mean(np.cos(2 * pi * Z), 1)) + 20 + np.e, -32.768, 32.768, 0.0, 4),
        "Griewank": (lambda Z: np.sum(Z ** 2, 1) / 4000 - np.prod(np.cos(Z / np.sqrt(i_w)), 1) + 1,
                     -600.0, 600.0, 0.0, 5),
        "Rastrigin": (lambda Z: 10 * D + np.sum(Z ** 2 - 10 * np.cos(2 * pi * Z), 1), -5.12, 5.12, 0.0, 6),
        "Schwefel": (lambda Z: -np.sum(Z * np.sin(np.sqrt(np.abs(Z))), 1), -500.0, 500.0, -418.9829 * D, None),
        "Yang": (lambda Z: np.sum(np.abs(Z), 1) * np.exp(-np.sum(np.sin(Z ** 2), 1)), -2 * pi, 2 * pi, 0.0, 8),
    }
    for name, (core, lb, ub, fstar, k) in cores.items():
        if k is None and Q is not None:
            continue
        o = _shift(D, ub, seed + k) if k is not None else np.zeros(D)
        if Q is None:
            fs[name] = (lambda X, c=core, o=o: c(X - o), lb, ub, fstar, o)
        else:
            fs[name] = (lambda X, c=core, o=o, Q=Q: c((X - o) @ Q.T), lb, ub, fstar, o)
    return fs


def rot_matrix(D, seed=77):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, D)))
    return q * np.sign(np.diag(r))


SETS_A = {"main": dict(D=30, seed=2027), "shift1": dict(D=30, seed=3027), "shift2": dict(D=30, seed=4027),
          "D10": dict(D=10, seed=2027), "D50": dict(D=50, seed=2027), "rot": dict(D=30, seed=2027, rot=True)}


def _ckpt_series(pairs, budget, n=100):
    fe = np.array([p[0] for p in pairs]); v = np.array([p[1] for p in pairs])
    out = []
    for c in np.linspace(budget / n, budget, n):
        j = np.searchsorted(fe, c, side="right") - 1
        out.append(float(v[max(j, 0)]))
    return out


def _one_a(setname, fname, alg, r):
    cfg = SETS_A[setname]
    D = cfg["D"]
    fs = make_functions3(D, cfg["seed"], rot_matrix(D) if cfg.get("rot") else None)
    f, lb, ub, fstar, _ = fs[fname]
    budget = 1000 * D
    ev = Evaluator(f, budget)
    t0 = time.time()
    run_pso3(ev, lb, ub, D, 30, np.random.default_rng(2027 + r), **CFG_A[alg])
    sec = time.time() - t0
    assert ev.fe == budget
    s = ev.stats
    return dict(err=ev.best - fstar, curve=(np.array(ev.curve) - fstar).tolist(), sec=sec,
                div=_ckpt_series(s["div"], budget), **{k: v for k, v in s.items() if k != "div"})


def part_a3(out, runs=30, n_jobs=-1):
    jobs = []
    for alg in CFG_A:
        for fn in make_functions3(30):
            jobs += [("main", fn, alg, r) for r in range(runs)]
    for sn in SETS_A:
        if sn == "main":
            continue
        cfg = SETS_A[sn]
        for fn in make_functions3(cfg["D"], cfg["seed"], np.eye(cfg["D"]) if cfg.get("rot") else None):
            for alg in ("PSO-base", "PSO-LE"):
                jobs += [(sn, fn, alg, r) for r in range(runs)]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_a)(*j) for j in jobs)
    agg = {}
    for (sn, fn, alg, r), x in zip(jobs, res):
        agg.setdefault(f"{sn}|{fn}|{alg}", []).append(x)
    outd = {}
    for k, L in agg.items():
        d = {key: [x[key] for x in L] for key in L[0] if key not in ("curve", "div")}
        d["curve_median"] = np.median([x["curve"] for x in L], 0).tolist()
        d["div_median"] = np.median([x["div"] for x in L], 0).tolist()
        outd[k] = d
        print(f"A3 {k:40s} mean {np.mean(d['err']):.3e} med {np.median(d['err']):.3e}", flush=True)
    json.dump(outd, open(os.path.join(out, "part_a3.json"), "w"))
    print(f"A3 done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


# ------------------------------------------------------------ feature selection (leakage-free)
def load_raw(name, split_seed):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    if name == "Ionosphere":
        X, y = datasets.fetch_openml(data_id=59, return_X_y=True, as_frame=False, parser="liac-arff")
        X = X.astype(float)
    elif name == "Synth":
        X, y = datasets.make_classification(n_samples=600, n_features=40, n_informative=8, random_state=7)
    else:
        X, y = {"BreastCancer": datasets.load_breast_cancer, "Wine": datasets.load_wine,
                "Digits": datasets.load_digits}[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=split_seed)
    return Xtr.astype(float), Xte.astype(float), ytr, yte


def _scale(fit_X, *others):
    """StandardScaler fitted on fit_X only. Per-feature, so subsetting columns afterwards equals
    Pipeline(StandardScaler, 5-NN) refitted on the selected columns."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(fit_X)
    return [sc.transform(fit_X)] + [sc.transform(o) for o in others]


class FSObjective3:
    """cost = 0.99 (1 - Acc_CV) + 0.01 |S|/d; Acc_CV = repeated 5x2 stratified CV of
    StandardScaler + 5-NN, the scaler fitted inside every internal training fold. Folds are fixed."""

    def __init__(self, Xtr, ytr, seed=42):
        from sklearn.model_selection import RepeatedStratifiedKFold
        self.d = Xtr.shape[1]
        self.y = ytr
        self.folds = []
        for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed).split(Xtr, ytr):
            A, B = _scale(Xtr[a], Xtr[b])
            self.folds.append((A, B, ytr[a], ytr[b]))
        self.cache = {}

    def cost_mask(self, m):
        m = np.asarray(m, bool)
        key = np.packbits(m).tobytes()
        if key in self.cache:
            return self.cache[key]
        if m.sum() == 0:
            c = 1.0
        else:
            from sklearn.neighbors import KNeighborsClassifier
            acc = np.mean([KNeighborsClassifier(5).fit(A[:, m], ya).score(B[:, m], yb)
                           for A, B, ya, yb in self.folds])
            c = 0.99 * (1 - acc) + 0.01 * m.sum() / self.d
        self.cache[key] = c
        return c

    def __call__(self, X):
        return np.array([self.cost_mask(x > 0.5) for x in X])


def test_acc3(Xtr, ytr, Xte, yte, m):
    from sklearn.neighbors import KNeighborsClassifier
    if m.sum() == 0:
        return float("nan")
    A, B = _scale(Xtr[:, m], Xte[:, m])
    return float(KNeighborsClassifier(5).fit(A, ytr).score(B, yte))


FS_METHODS = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE", "PSO-LE-fixed", "PSO-LE-gauss"]
CFG_B = {}           # filled by tune_b3


def _one_b(ds, split, alg, r, cfg=None, budget=1000, N=20):
    Xtr, Xte, ytr, yte = load_raw(ds, 1000 + split)
    obj = FSObjective3(Xtr, ytr)
    rng = np.random.default_rng(2027 + r)
    t0 = time.time()
    extra = {}
    if alg == "BHHO":
        ev = run_bhho_fs(obj, budget, N, rng)
        m = ev.best_mask.astype(bool)
    else:
        ev = Evaluator(obj, budget)
        if alg in ("GA", "FA", "GWO", "WOA", "HHO"):
            ALGOS[alg](ev, 0.0, 1.0, obj.d, N, rng)
        else:
            run_pso3(ev, 0.0, 1.0, obj.d, N, rng, **cfg)
            extra = {k: ev.stats[k] for k in ("iters", "attempts", "accepted", "stag_evals", "episodes")}
        m = ev.best_x > 0.5
    sec = time.time() - t0
    assert ev.fe == budget
    return dict(cost=float(ev.best), test_acc=test_acc3(Xtr, ytr, Xte, yte, m), n_feat=int(m.sum()),
                sec=sec, curve=list(map(float, ev.curve)), **extra)


def tune_b3(out, runs=5, N=20, budget=1000, n_jobs=-1):
    from sklearn.model_selection import RepeatedStratifiedKFold  # noqa: F401 (import check)
    data = {ds: load_raw(ds, 42) for ds in ("Ionosphere", "Synth")}

    def one(an, gi, cfg, ds, r):
        Xtr, _, ytr, _ = data[ds]                                # test part never touched
        obj = FSObjective3(Xtr, ytr)
        ev = Evaluator(obj, budget)
        run_pso(ev, 0.0, 1.0, obj.d, N, np.random.default_rng(900 + r), **cfg)
        return ev.best

    res = {}
    for an, grid in (("PSO", PSO_GRID), ("LE-PSO", LE_GRID)):
        jobs = [(an, gi, cfg, ds, r) for gi, cfg in enumerate(grid) for ds in data for r in range(runs)]
        vals = Parallel(n_jobs=n_jobs)(delayed(one)(*j) for j in jobs)
        means = np.zeros((len(grid), 2))
        for (an_, gi, cfg, ds, r), v in zip(jobs, vals):
            means[gi, list(data).index(ds)] += v / runs
        score = means.mean(1)
        best = int(np.argmin(score))
        res[an] = {"grid": grid, "mean_cost": means.tolist(), "score": score.tolist(), "chosen": best}
        print("TUNE-B3", an, [round(x, 4) for x in score], "->", grid[best], flush=True)
    json.dump(res, open(os.path.join(out, "tune_b3.json"), "w"), indent=1)
    le = res["LE-PSO"]["grid"][res["LE-PSO"]["chosen"]]
    CFG_B.update({"PSO": dict(res["PSO"]["grid"][res["PSO"]["chosen"]]), "PSO-base": dict(BASE),
                  "PSO-LE": dict(BASE, **le), "PSO-LE-fixed": dict(BASE, **le, adaptive=False),
                  "PSO-LE-gauss": dict(BASE, **le, step="gauss")})
    print("CFG_B", CFG_B, flush=True)


def part_b3(out, datasets, splits=10, runs=5, n_jobs=-1, methods=None, budget=1000):
    methods = methods or FS_METHODS
    jobs = [(ds, s, a, r) for ds in datasets for s in range(splits) for a in methods for r in range(runs)]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_b)(*j, cfg=CFG_B.get(j[2]), budget=budget) for j in jobs)
    outd = {}
    for (ds, s, a, r), x in zip(jobs, res):
        outd.setdefault(f"{ds}|{a}", []).append(dict(split=s, run=r, **x))
    for ds in datasets:
        full = []
        for s in range(splits):
            Xtr, Xte, ytr, yte = load_raw(ds, 1000 + s)
            full.append(test_acc3(Xtr, ytr, Xte, yte, np.ones(Xtr.shape[1], bool)))
        d_ = load_raw(ds, 1000)[0].shape[1]
        outd[f"{ds}|ALL"] = [dict(split=s, run=0, test_acc=a, n_feat=d_) for s, a in enumerate(full)]
        for a in methods:
            L = outd[f"{ds}|{a}"]
            print(f"B3 {ds:12s} {a:13s} acc {np.nanmean([x['test_acc'] for x in L]):.4f} "
                  f"k {np.mean([x['n_feat'] for x in L]):.1f} cost {np.mean([x['cost'] for x in L]):.4f} "
                  f"sec {np.mean([x['sec'] for x in L]):.1f}", flush=True)
    tag = "_".join(datasets)
    json.dump(outd, open(os.path.join(out, f"part_b3_{tag}.json"), "w"))
    print(f"B3 done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


def env_info(out):
    import sklearn, scipy, joblib
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__, cpus=os.cpu_count(),
                machine=platform.machine(), gauss_sigma={b: gauss_sigma(b) for b in (1.3, 1.5)})
    json.dump(info, open(os.path.join(out, "env.json"), "w"), indent=1)
    print("ENV", info, flush=True)


# =====================================================================================
# v4 additions (PREREG_V4.md). Appended to si_bench_v3.py to form si_bench_v4.py.
# run_pso4 = run_pso3 + counters; it draws exactly the same random numbers (gate vs v3).
# =====================================================================================
SCHWEFEL_XSTAR = 420.968746


def _xstar(fname, o):
    return np.full_like(o, SCHWEFEL_XSTAR) if fname == "Schwefel" else o


def run_pso4(ev, lb, ub, D, N, rng, w_mode="lin", c=2.0, elite_m=0, beta=1.5, stag_lim=10,
             step="levy", adaptive=True, bound="clip", iter_cap=None):
    """run_pso3 with extra logs. iter_cap: stop after that many swarm updates, w driven by k/iter_cap."""
    X = rng.uniform(lb, ub, (N, D))
    vmax = 0.2 * (ub - lb)
    V = np.zeros((N, D))
    F = ev(X)
    P, FP = X.copy(), F.copy()
    FG = FP.min()
    stag = 0
    tol = 1e-12 * (ub - lb)
    scale = np.sqrt(D) * (ub - lb)
    st = dict(iters=0, attempts=0, accepted=0, stag_evals=0, hit=0, coords=0, zero=0, zero_bound=0, walk_coords=0,
              by_tau=np.zeros((4, 2), int), by_stag=np.zeros((2, 2), int), by_zero=np.zeros((2, 2), int),
              by_rank=np.zeros((6, 2), int), step_pre=[], step_post=[], step_post_acc=[], clipped=0,
              clipped_acc=0, rel_imp=[], pdiv=[])
    while not ev.done and (iter_cap is None or st["iters"] < iter_cap):
        fe0 = ev.fe
        stalled = stag >= stag_lim
        tau_w = st["iters"] / iter_cap if iter_cap else ev.tau
        w = 0.9 - 0.5 * tau_w if w_mode == "lin" else 0.7298
        G = P[int(np.argmin(FP))]
        r1, r2 = rng.random((N, D)), rng.random((N, D))
        V = np.clip(w * V + c * r1 * (P - X) + c * r2 * (G - X), -vmax, vmax)
        X, hit, V = _bound(X + V, lb, ub, bound, V)
        F = ev(X)
        n = ev.fe - fe0
        st["hit"] += int(hit[:n].sum()); st["coords"] += n * D
        imp = F < FP
        P[imp], FP[imp] = X[imp], F[imp]
        if elite_m > 0:
            m = elite_m * (2 if (adaptive and stalled) else 1)
            for rank, k in enumerate(np.argsort(FP)[:m]):
                if ev.done:
                    break
                tb = min(3, int(4 * ev.tau)) if not iter_cap else min(3, int(4 * st["iters"] / iter_cap))
                a, b = rng.choice(N, 2, replace=False)
                L = levy(D, rng, beta) if step == "levy" else rng.normal(0.0, gauss_sigma(beta), D)
                diff = P[a] - P[b]
                zd = np.abs(diff) <= tol
                st["zero"] += int(zd.sum()); st["walk_coords"] += D
                st["zero_bound"] += int((zd & ((P[a] <= lb) | (P[a] >= ub))).sum())
                raw = P[k] + L * diff
                z, hz, _ = _bound(raw, lb, ub, bound)
                fz = ev(z)[0]
                st["attempts"] += 1; st["hit"] += int(hz.sum()); st["coords"] += D
                pre = float(np.linalg.norm(L * diff) / scale); post = float(np.linalg.norm(z - P[k]) / scale)
                st["step_pre"].append(pre); st["step_post"].append(post)
                cl = bool(hz.any()); st["clipped"] += cl
                acc = bool(fz < FP[k])
                for arr, i in ((st["by_tau"], tb), (st["by_stag"], int(stalled)), (st["by_zero"], int(zd.any())),
                               (st["by_rank"], min(rank, 5))):
                    arr[i, 0] += 1; arr[i, 1] += acc
                if acc:
                    st["rel_imp"].append(float((FP[k] - fz) / (abs(FP[k]) + 1e-300)))
                    st["step_post_acc"].append(post); st["clipped_acc"] += cl
                    P[k], FP[k] = z, fz
                    st["accepted"] += 1
        if stalled:
            st["stag_evals"] += ev.fe - fe0
        fg = FP.min()
        if fg < FG:
            stag = 0
        else:
            stag += 1
        FG = min(FG, fg)
        st["iters"] += 1
        st["pdiv"].append((ev.fe, float(np.mean(np.linalg.norm(P - P.mean(0), axis=1)) / scale)))
    st["best_p"] = P[int(np.argmin(FP))].copy()
    ev.stats = st
    return ev


def _summ(st, budget):
    q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])] if len(v) else [np.nan] * 3
    return dict(iters=st["iters"], attempts=st["attempts"], accepted=st["accepted"], stag_evals=st["stag_evals"],
                hit=st["hit"], coords=st["coords"], zero=st["zero"], zero_bound=st["zero_bound"],
                walk_coords=st["walk_coords"], by_tau=st["by_tau"].tolist(), by_stag=st["by_stag"].tolist(),
                by_zero=st["by_zero"].tolist(), by_rank=st["by_rank"].tolist(), step_pre_q=q(st["step_pre"]),
                step_post_q=q(st["step_post"]), step_post_acc_q=q(st["step_post_acc"]), clipped=st["clipped"],
                clipped_acc=st["clipped_acc"], rel_imp=st["rel_imp"],
                pdiv=_ckpt_series(st["pdiv"], budget) if st["pdiv"] else [])


FACT = {"lin-2.0-off": dict(w_mode="lin", c=2.0), "lin-2.0-on": dict(w_mode="lin", c=2.0, elite_m=1, beta=1.3),
        "const-1.49445-off": dict(w_mode="const", c=1.49445),
        "lin-1.49445-off": dict(w_mode="lin", c=1.49445), "const-2.0-off": dict(w_mode="const", c=2.0),
        "lin-1.49445-on": dict(w_mode="lin", c=1.49445, elite_m=1, beta=1.3),
        "const-2.0-on": dict(w_mode="const", c=2.0, elite_m=1, beta=1.3),
        "const-1.49445-on": dict(w_mode="const", c=1.49445, elite_m=1, beta=1.3)}
NEW_FACT = ["lin-1.49445-off", "const-2.0-off", "lin-1.49445-on", "const-2.0-on", "const-1.49445-on"]


def _one_a4(kind, fname, alg, r):
    fs = make_functions3(30, 2027)
    f, lb, ub, fstar, o = fs[fname]
    rng = np.random.default_rng(2027 + r)
    t0 = time.time()
    if kind == "diag":
        ev = Evaluator(f, 30000)
        run_pso4(ev, lb, ub, 30, 30, rng, **CFG_A[alg])
        assert ev.fe == 30000
    elif kind == "iter":
        ev = Evaluator(f, 40000)
        run_pso4(ev, lb, ub, 30, 30, rng, **CFG_A[alg.replace("-iter", "")], iter_cap=999)
        assert ev.stats["iters"] == 999 and ev.fe < 40000
    else:                                                  # factorial cell
        ev = Evaluator(f, 30000)
        run_pso4(ev, lb, ub, 30, 30, rng, **FACT[alg])
        assert ev.fe == 30000
    sec = time.time() - t0
    st = ev.stats
    out = dict(err=ev.best - fstar, nfe=ev.fe, sec=sec)
    if kind == "diag":
        bp = st["best_p"]; xs = _xstar(fname, o)
        tolb = 1e-12 * (ub - lb)
        pin = (np.abs(bp - lb) <= tolb) | (np.abs(bp - ub) <= tolb)
        fixd = bp.copy(); fixd[pin] = xs[pin]
        out.update(_summ(st, 30000), pinned=int(pin.sum()),
                   err_unpinned=float(f(fixd[None])[0] - fstar), err_best_p=float(f(bp[None])[0] - fstar))
    elif kind == "iter":
        out.update(iters=st["iters"], attempts=st["attempts"], accepted=st["accepted"])
    return out


def part_a4(out, runs=30, n_jobs=-1):
    FUNS = list(make_functions3(30))
    jobs = [("diag", fn, a, r) for a in ("PSO-base", "PSO-LE") for fn in FUNS for r in range(runs)]
    jobs += [("iter", fn, a, r) for a in ("PSO-base-iter", "PSO-LE-iter") for fn in FUNS for r in range(runs)]
    jobs += [("fact", fn, a, r) for a in NEW_FACT for fn in FUNS for r in range(runs)]
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_a4)(*j) for j in jobs)
    agg = {}
    for (kind, fn, a, r), x in zip(jobs, res):
        agg.setdefault(f"{kind}|{fn}|{a}", []).append(x)
    json.dump(agg, open(os.path.join(out, "part_a4.json"), "w"))
    for k, L in agg.items():
        print(f"A4 {k:36s} med {np.median([x['err'] for x in L]):.3e} nfe {np.mean([x['nfe'] for x in L]):.0f}", flush=True)
    print(f"A4 done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


# ------------------------------------------------------------------ feature selection v4
class FSObjective4(FSObjective3):
    """FSObjective3 + request / cache counters. Same costs, same cache."""

    def __init__(self, Xtr, ytr, seed=42):
        super().__init__(Xtr, ytr, seed)
        self.req = 0; self.hits = 0; self.empty = 0; self.fits = 0

    def cost_mask(self, m):
        m = np.asarray(m, bool)
        self.req += 1
        empty = not m.any()
        self.empty += empty
        if np.packbits(m).tobytes() in self.cache:
            self.hits += 1
        elif not empty:
            self.fits += len(self.folds)
        return super().cost_mask(m)

    def counts(self):
        uniq = sum(1 for k in self.cache if np.unpackbits(np.frombuffer(k, np.uint8)).any())
        return dict(requests=self.req, cache_hits=self.hits, empty_requests=self.empty, unique_nonempty=uniq,
                    classifier_fits=self.fits)


def _one_b4(ds, split, alg, r, cfg=None, budget=1000, N=20):
    Xtr, Xte, ytr, yte = load_raw(ds, 1000 + split)
    obj = FSObjective4(Xtr, ytr)
    t0 = time.time()
    extra = {}
    if alg in ("PSO-base", "PSO-LE"):
        ev = Evaluator(obj, budget)
        run_pso4(ev, 0.0, 1.0, obj.d, N, np.random.default_rng(2027 + r), **cfg)
        assert ev.fe == budget
        st = ev.stats
        extra = dict(iters=st["iters"], attempts=st["attempts"], accepted=st["accepted"], by_tau=st["by_tau"].tolist(),
                     by_zero=st["by_zero"].tolist(), zero=st["zero"], walk_coords=st["walk_coords"])
        m = ev.best_x > 0.5; cost = float(ev.best)
    elif alg == "Random":
        ev = Evaluator(obj, budget)
        rng = np.random.default_rng(2027 + r)
        while not ev.done:
            ev(rng.uniform(0.0, 1.0, (N, obj.d)))
        assert ev.fe == budget
        m = ev.best_x > 0.5; cost = float(ev.best)
    elif alg == "SFS":
        d = obj.d; S = np.zeros(d, bool); cost = 1.0; used = 0
        while used < budget and not S.all():
            best_j, best_c = None, cost
            for j in np.flatnonzero(~S):
                if used >= budget:
                    break
                T = S.copy(); T[j] = True; cj = obj.cost_mask(T); used += 1
                if cj < best_c:
                    best_j, best_c = j, cj
            if best_j is None:
                break
            S[best_j] = True; cost = best_c
        m = S; extra = dict(nfe=used)
    elif alg == "MI":
        from sklearn.feature_selection import mutual_info_classif
        A, = _scale(Xtr)
        order = np.argsort(-mutual_info_classif(A, ytr, random_state=0), kind="stable")
        best = (np.inf, None)
        for k in range(1, obj.d + 1):
            T = np.zeros(obj.d, bool); T[order[:k]] = True
            ck = obj.cost_mask(T)
            if ck < best[0]:
                best = (ck, T)
        cost, m = float(best[0]), best[1]; extra = dict(nfe=obj.d)
    elif alg == "Exhaustive":
        d = obj.d; bestc, bestm, allc = np.inf, None, []
        for i in range(1, 2 ** d):
            T = np.array([(i >> j) & 1 for j in range(d)], bool)
            ci = obj.cost_mask(T); allc.append(ci)
            if ci < bestc - 1e-15 or (abs(ci - bestc) <= 1e-15 and T.sum() < bestm.sum()):
                bestc, bestm = ci, T
        cost, m = float(bestc), bestm; extra = dict(nfe=2 ** d - 1, n_opt=int(np.sum(np.abs(np.array(allc) - bestc) <= 1e-12)))
    sec = time.time() - t0
    return dict(cost=cost, test_acc=test_acc3(Xtr, ytr, Xte, yte, m), n_feat=int(m.sum()), sec=sec,
                mask=np.flatnonzero(m).tolist(), **obj.counts(), **extra)


CFG_B4 = {"PSO-base": dict(BASE), "PSO-LE": dict(BASE, elite_m=3, beta=1.3)}   # v3 tuned FS settings (tune_b3.json)


def part_b4(out, datasets, splits=10, runs=5, n_jobs=-1):
    jobs = []
    for ds in datasets:
        for s in range(splits):
            jobs += [(ds, s, a, r) for a in ("PSO-base", "PSO-LE", "Random") for r in range(runs)]
            jobs += [(ds, s, "SFS", 0), (ds, s, "MI", 0)]
            if ds == "Wine":
                jobs.append((ds, s, "Exhaustive", 0))
    t0 = time.time()
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_b4)(*j, cfg=CFG_B4.get(j[2])) for j in jobs)
    outd = {}
    for (ds, s, a, r), x in zip(jobs, res):
        outd.setdefault(f"{ds}|{a}", []).append(dict(split=s, run=r, **x))
    # sequential timing (n_jobs = 1): split 0, runs 0..4
    for ds in datasets:
        for a in ("PSO-base", "PSO-LE"):
            outd[f"{ds}|{a}|seqtime"] = [_one_b4(ds, 0, a, r, cfg=CFG_B4[a])["sec"] for r in range(runs)]
    tag = "_".join(datasets)
    json.dump(outd, open(os.path.join(out, f"part_b4_{tag}.json"), "w"))
    for k, L in outd.items():
        if not k.endswith("seqtime"):
            print(f"B4 {k:24s} acc {np.nanmean([x['test_acc'] for x in L]):.4f} cost {np.mean([x['cost'] for x in L]):.4f} "
                  f"k {np.mean([x['n_feat'] for x in L]):.1f} fits {np.mean([x['classifier_fits'] for x in L]):.0f}", flush=True)
    print(f"B4 done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--part", default="a")
    ap.add_argument("--datasets", default="Wine,BreastCancer")
    ap.add_argument("--n_jobs", type=int, default=-1)
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    env_info(a.out)
    if "a" in a.part:
        part_a4(a.out, n_jobs=a.n_jobs)
    if "b" in a.part:
        part_b4(a.out, a.datasets.split(","), n_jobs=a.n_jobs)
