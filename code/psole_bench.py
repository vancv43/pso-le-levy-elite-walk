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
"""Controlled comparison of PSO-LE (inertia-weight PSO + Levy-guided elite walk) with PSO-base, one-factor
ablations, tuned swarm and evolutionary baselines, on shifted test functions and wrapper feature selection.

Random numbers. Run r uses np.random.SeedSequence(seed + r) spawned into three independent streams:
  init  - the initial population (shared by every method, so run r starts from the same points),
  main  - every random draw of the optimizer itself (for PSO: r1, r2 of the velocity update),
  walk  - every draw of the elite walk (elite donors a, b and the Levy or Gaussian step).
PSO-base and PSO-LE therefore consume identical swarm draws; the walk never shifts the swarm stream.

Budgets are counted in objective evaluations. The Evaluator truncates a batch at the budget, so every
equal-budget run ends with exactly B evaluations (checked by assertions).

Usage:  python psole_bench.py --part funcs --out results
        python psole_bench.py --part fs --datasets Wine,BreastCancer --out results
"""
import argparse
import json
import os
import platform
import time
from math import gamma, pi, sin

import numpy as np
from joblib import Parallel, delayed


# =================================================================== random streams and evaluator
def streams(seed):
    """Three independent generators (init, main, walk) from one seed."""
    a, b, c = np.random.SeedSequence(seed).spawn(3)
    return np.random.default_rng(a), np.random.default_rng(b), np.random.default_rng(c)


class Evaluator:
    """Counts evaluations, never exceeds the budget, records the best-so-far value at 100 checkpoints."""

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
        f = np.full(len(X), np.inf)                 # points beyond the budget are not evaluated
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
    """Mantegna (1994): L = u / |v|^(1/beta), u ~ N(0, sigma_u^2), v ~ N(0, 1), per coordinate."""
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) /
             (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, shape)
    v = rng.normal(0, 1, shape)
    return u / (np.abs(v) ** (1 / beta) + 1e-300)


_GSIG = {}


def gauss_sigma(beta):
    """sigma_G with median |N(0, sigma_G^2)| = median |Mantegna step| (10^6 draws, seed 0); 0.67448975 = median |N(0,1)|."""
    if beta not in _GSIG:
        med = np.median(np.abs(levy(1_000_000, np.random.default_rng(0), beta)))
        _GSIG[beta] = float(med / 0.6744897501960817)
    return _GSIG[beta]


def _bound(Y, lb, ub, mode, V=None):
    """clip = projection onto the box; reflect = mirror at the wall and reverse the velocity component."""
    hit = (Y < lb) | (Y > ub)
    if mode == "clip":
        return np.clip(Y, lb, ub), hit, V
    Y = np.where(Y > ub, 2 * ub - Y, Y)
    Y = np.where(Y < lb, 2 * lb - Y, Y)
    if V is not None:
        V = np.where(hit, -V, V)
    return np.clip(Y, lb, ub), hit, V


# =================================================================== PSO, PSO-base, PSO-LE and ablations
def run_pso(ev, lb, ub, X0, rng, rng_walk=None, w_mode="lin", c=2.0, elite_m=0, beta=1.3, stag_lim=10,
            step="levy", adaptive=True, bound="clip", iter_cap=None, accept=True):
    """Inertia-weight PSO (Kennedy & Eberhart 1995; Shi & Eberhart 1998), velocity clamp 0.2 (u - l).
    elite_m > 0 adds the Levy-guided elite walk after each swarm update:
        K = indices of the m best personal bests (2m when the best has not improved for stag_lim iterations),
        for k in K (rank order): a != b uniform from {0..N-1}; z = bound(p_k + L * (p_a - p_b));
        p_k <- z if f(z) < f(p_k) (strict; ties keep the memory; the owner particle does not move).
    The global best is recomputed at the start of each iteration; the stagnation counter after the walk.
    step='gauss', adaptive=False and bound='reflect' are the one-factor ablations.
    iter_cap stops after that many swarm updates, with w driven by k / iter_cap (equal-update comparison).
    accept=False discards every walk trial (used only by the stream-separation test)."""
    rng_walk = rng if rng_walk is None else rng_walk
    N, D = X0.shape
    X = X0.copy()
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
              step_pre=[], step_post=[], clipped=0, clipped_acc=0, rel_imp=[], pdiv=[])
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
            for k in np.argsort(FP)[:m]:
                if ev.done:
                    break
                tb = min(3, int(4 * (st["iters"] / iter_cap if iter_cap else ev.tau)))
                a, b = rng_walk.choice(N, 2, replace=False)
                L = levy(D, rng_walk, beta) if step == "levy" else rng_walk.normal(0.0, gauss_sigma(beta), D)
                diff = P[a] - P[b]
                zd = np.abs(diff) <= tol
                st["zero"] += int(zd.sum()); st["walk_coords"] += D
                st["zero_bound"] += int((zd & ((P[a] <= lb) | (P[a] >= ub))).sum())
                z, hz, _ = _bound(P[k] + L * diff, lb, ub, bound)
                fz = ev(z)[0]
                st["attempts"] += 1; st["hit"] += int(hz.sum()); st["coords"] += D
                st["step_pre"].append(float(np.linalg.norm(L * diff) / scale))
                st["step_post"].append(float(np.linalg.norm(z - P[k]) / scale))
                cl = bool(hz.any()); st["clipped"] += cl
                acc = bool(fz < FP[k]) and accept
                for arr, i in ((st["by_tau"], tb), (st["by_stag"], int(stalled)), (st["by_zero"], int(zd.any()))):
                    arr[i, 0] += 1; arr[i, 1] += acc
                if acc:
                    st["rel_imp"].append(float((FP[k] - fz) / (abs(FP[k]) + 1e-300)))
                    st["clipped_acc"] += cl
                    P[k], FP[k] = z, fz
                    st["accepted"] += 1
        if stalled:
            st["stag_evals"] += ev.fe - fe0
        fg = FP.min()
        stag = 0 if fg < FG else stag + 1
        FG = min(FG, fg)
        st["iters"] += 1
        st["pdiv"].append((ev.fe, float(np.mean(np.linalg.norm(P - P.mean(0), axis=1)) / scale)))
    st["best_p"] = P[int(np.argmin(FP))].copy()
    st["X"] = X
    ev.stats = st
    return ev


# =================================================================== baselines (reference update rules)
def run_ga(ev, lb, ub, X0, rng, pc=0.9, eta=20.0):
    """Real-coded GA: binary tournament, SBX (Deb & Agrawal 1995, eta_c = eta, per-variable swap 0.5),
    polynomial mutation (eta_m = eta, p_m = 1/D), one elite."""
    N, D = X0.shape
    pm = 1.0 / D
    X = X0.copy()
    F = ev(X)
    while not ev.done:
        def tour():
            i, j = rng.integers(N, size=2)
            return i if F[i] < F[j] else j
        kids = []
        while len(kids) < N - 1:
            p1, p2 = X[tour()].copy(), X[tour()].copy()
            if rng.random() < pc:
                u = rng.random(D)
                bq = np.where(u <= 0.5, (2 * u) ** (1 / (eta + 1)), (1 / (2 * (1 - u))) ** (1 / (eta + 1)))
                swap = rng.random(D) < 0.5
                c1 = 0.5 * ((1 + bq) * p1 + (1 - bq) * p2)
                c2 = 0.5 * ((1 - bq) * p1 + (1 + bq) * p2)
                p1, p2 = np.where(swap, c1, p1), np.where(swap, c2, p2)
            for ch in (p1, p2):
                mk = rng.random(D) < pm
                u = rng.random(D)
                dq = np.where(u < 0.5, (2 * u) ** (1 / (eta + 1)) - 1, 1 - (2 * (1 - u)) ** (1 / (eta + 1)))
                ch[mk] = ch[mk] + dq[mk] * (ub - lb)
                kids.append(np.clip(ch, lb, ub))
        kids = np.array(kids[:N - 1])
        fk = ev(kids)
        e = int(np.argmin(F))
        X = np.vstack([X[e], kids]); F = np.concatenate([[F[e]], fk])
    return ev


def run_fa(ev, lb, ub, X0, rng, alpha0=0.2, gam=1.0, beta0=1.0, beta_min=0.2):
    """Firefly algorithm (Yang 2010): beta = (beta0 - beta_min) exp(-gamma r^2) + beta_min,
    random step alpha (U - 0.5)(u - l), alpha reduced from alpha0 to 1e-4/0.9 alpha0 over the budget."""
    N, D = X0.shape
    X = X0.copy()
    F = ev(X)
    scale = ub - lb
    while not ev.done:
        alpha = alpha0 * (1e-4 / 0.9) ** ev.tau
        order = np.argsort(F); X, F = X[order], F[order]
        Xo = X.copy(); Xn = X.copy()
        for i in range(N):
            for j in range(N):
                if F[j] < F[i]:
                    r2 = np.sum((Xn[i] - Xo[j]) ** 2)
                    bt = (beta0 - beta_min) * np.exp(-gam * r2) + beta_min
                    Xn[i] = Xn[i] * (1 - bt) + Xo[j] * bt + alpha * (rng.random(D) - 0.5) * scale
        X = np.clip(Xn, lb, ub)
        F = ev(X)
    return ev


def run_gwo(ev, lb, ub, X0, rng, a0=2.0):
    """Grey wolf optimizer (Mirjalili et al. 2014); a decreases linearly from a0 to 0; archived alpha/beta/delta."""
    N, D = X0.shape
    X = X0.copy()
    F = ev(X)
    o = np.argsort(F)[:3]
    L, FL = X[o].copy(), F[o].copy()
    while not ev.done:
        a = a0 * (1 - ev.tau)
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


def run_woa(ev, lb, ub, X0, rng, b=1.0):
    """Whale optimization algorithm (Mirjalili & Lewis 2016), update rules of the reference WOA.m; spiral constant b."""
    N, D = X0.shape
    X = X0.copy()
    F = ev(X)
    g = int(np.argmin(F)); Ld, FLd = X[g].copy(), F[g]
    while not ev.done:
        a = 2.0 * (1 - ev.tau)
        a2 = -1.0 - ev.tau
        for i in range(N):
            r1, r2 = rng.random(), rng.random()
            A, C = 2 * a * r1 - a, 2 * r2
            l = (a2 - 1) * rng.random() + 1
            p = rng.random()
            for j in range(D):
                if p < 0.5:
                    if abs(A) >= 1:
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


def run_hho(ev, lb, ub, X0, rng, beta=1.5, ls=0.01):
    """Harris hawks optimization (Heidari et al. 2019), update rules of HHO.m; Levy flight ls * LF(beta)."""
    N, D = X0.shape
    X = X0.copy()
    F = ev(X)
    g = int(np.argmin(F)); R, FR = X[g].copy(), F[g]
    while not ev.done:
        for i in range(N):
            if ev.done:
                break
            Xm = X.mean(0)
            E = 2 * (2 * rng.random() - 1) * (1 - ev.tau)
            J = 2 * (1 - rng.random())
            if abs(E) >= 1:
                if rng.random() >= 0.5:
                    xr = X[rng.integers(N)]
                    c = xr - rng.random() * np.abs(xr - 2 * rng.random() * X[i])
                else:
                    c = (R - Xm) - rng.random() * ((ub - lb) * rng.random() + lb)
                X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
            else:
                r = rng.random()
                if r >= 0.5 and abs(E) >= 0.5:
                    c = (R - X[i]) - E * np.abs(J * R - X[i])
                    X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
                elif r >= 0.5:
                    c = R - E * np.abs(R - X[i])
                    X[i] = np.clip(c, lb, ub); F[i] = ev(X[i])[0]
                else:
                    base = X[i] if abs(E) >= 0.5 else Xm
                    y = np.clip(R - E * np.abs(J * R - base), lb, ub)
                    fy = ev(y)[0]
                    if fy < F[i]:
                        X[i], F[i] = y, fy
                    elif not ev.done:
                        z = np.clip(y + rng.random(D) * ls * levy(D, rng, beta), lb, ub)
                        fz = ev(z)[0]
                        if fz < F[i]:
                            X[i], F[i] = z, fz
        g = int(np.argmin(F))
        if F[g] < FR:
            R, FR = X[g].copy(), F[g]
    return ev


ALGOS = {"PSO": run_pso, "GA": run_ga, "FA": run_fa, "GWO": run_gwo, "WOA": run_woa, "HHO": run_hho}

# tuning grids: four settings per method, the published default included, first listed wins a tie
GRIDS = {
    "PSO": [dict(w_mode="lin", c=2.0), dict(w_mode="lin", c=1.49445),
            dict(w_mode="const", c=2.0), dict(w_mode="const", c=1.49445)],
    "PSO-LE": [dict(elite_m=1, beta=1.3), dict(elite_m=1, beta=1.5),
               dict(elite_m=3, beta=1.3), dict(elite_m=3, beta=1.5)],
    "GA": [dict(pc=0.9, eta=20.0), dict(pc=0.9, eta=5.0), dict(pc=0.7, eta=20.0), dict(pc=0.7, eta=5.0)],
    "FA": [dict(alpha0=0.2, gam=1.0), dict(alpha0=0.2, gam=0.1), dict(alpha0=0.5, gam=1.0), dict(alpha0=0.5, gam=0.1)],
    "GWO": [dict(a0=2.0), dict(a0=1.5), dict(a0=2.5), dict(a0=3.0)],
    "WOA": [dict(b=1.0), dict(b=0.5), dict(b=1.5), dict(b=2.0)],
    "HHO": [dict(beta=1.5, ls=0.01), dict(beta=1.3, ls=0.01), dict(beta=1.5, ls=0.1), dict(beta=1.3, ls=0.1)],
}
GRIDS["BHHO"] = GRIDS["HHO"]
BASE = dict(w_mode="lin", c=2.0)                     # PSO-base = the swarm settings of PSO-LE, not tuned


def configs(tuned):
    """Experiment configurations from the tuning result {method: chosen setting}."""
    le = dict(BASE, **tuned["PSO-LE"])
    cfg = {"PSO": ("PSO", dict(tuned["PSO"])), "PSO-base": ("PSO", dict(BASE)), "PSO-LE": ("PSO", le),
           "PSO-LE-fixed": ("PSO", dict(le, adaptive=False)), "PSO-LE-gauss": ("PSO", dict(le, step="gauss")),
           "PSO-base-reflect": ("PSO", dict(BASE, bound="reflect")), "PSO-LE-reflect": ("PSO", dict(le, bound="reflect"))}
    for a in ("GA", "FA", "GWO", "WOA", "HHO", "BHHO"):
        if a in tuned:
            cfg[a] = (a, dict(tuned[a]))
    return cfg


def run_method(ev, lb, ub, X0, rngs, alg, params):
    _, rng, rng_walk = rngs
    if alg == "PSO":
        return run_pso(ev, lb, ub, X0, rng, rng_walk, **params)
    return ALGOS[alg](ev, lb, ub, X0, rng, **params)


# =================================================================== test functions (Yang 2010, Appendix A)
def _shift(D, ub, seed):
    return np.random.default_rng(seed).uniform(-0.4 * ub, 0.4 * ub, D)


SCHWEFEL_XSTAR = 420.968746                          # per coordinate; f* = -418.9829 D (rounded reference)


def make_functions(D=30, seed=2027, Q=None):
    """name -> (f(X batch), lb, ub, f*, o). Shifted: f(x) = g(z), z = x - o (rotated: z = Q (x - o)),
    o_k ~ U(-0.4 u, 0.4 u) from default_rng(seed + k). Rosenbrock is written in z + 1 so its optimum is at o.
    Schwefel is not shifted (optimum 420.9687 per coordinate) and is omitted from the rotated set."""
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
        o = _shift(D, ub, seed + k) if k is not None else np.full(D, SCHWEFEL_XSTAR)
        if k is None:
            fs[name] = (lambda X, c=core: c(X), lb, ub, fstar, o)
        elif Q is None:
            fs[name] = (lambda X, c=core, o=o: c(X - o), lb, ub, fstar, o)
        else:
            fs[name] = (lambda X, c=core, o=o, Q=Q: c((X - o) @ Q.T), lb, ub, fstar, o)
    return fs


def make_tuning_functions(D=30, seed=2027):
    """Yang (2010) App. A functions kept out of testing: sum of different powers (shifted) and Michalewicz."""
    o = _shift(D, 1.0, seed + 20)
    ex = np.arange(2, D + 2)
    i_w = np.arange(1, D + 1)
    return {"SumPowers": (lambda X: np.sum(np.abs(X - o) ** ex, 1), -1.0, 1.0),
            "Michalewicz": (lambda X: -np.sum(np.sin(X) * np.sin(i_w * X ** 2 / pi) ** 20, 1), 0.0, pi)}


def rot_matrix(D, seed=77):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(D, D)))
    return q * np.sign(np.diag(r))


SETS = {"main": dict(D=30, seed=2027), "shift1": dict(D=30, seed=3027), "shift2": dict(D=30, seed=4027),
        "D10": dict(D=10, seed=2027), "D50": dict(D=50, seed=2027), "rot": dict(D=30, seed=2027, rot=True)}


def get_set(name):
    c = SETS[name]
    return make_functions(c["D"], c["seed"], rot_matrix(c["D"]) if c.get("rot") else None), c["D"]


def _ckpt_series(pairs, budget, n=100):
    fe = np.array([p[0] for p in pairs]); v = np.array([p[1] for p in pairs])
    out = []
    for c in np.linspace(budget / n, budget, n):
        j = np.searchsorted(fe, c, side="right") - 1
        out.append(float(v[max(j, 0)]))
    return out


def _pso_summary(st, budget, f, fstar, o, lb, ub):
    q = lambda v: [float(x) for x in np.percentile(v, [25, 50, 75])] if len(v) else [float("nan")] * 3
    bp = st["best_p"]
    tolb = 1e-12 * (ub - lb)
    pin = (np.abs(bp - lb) <= tolb) | (np.abs(bp - ub) <= tolb)
    fixd = bp.copy(); fixd[pin] = o[pin]
    return dict(iters=st["iters"], attempts=st["attempts"], accepted=st["accepted"], stag_evals=st["stag_evals"],
                hit=st["hit"], coords=st["coords"], zero=st["zero"], zero_bound=st["zero_bound"],
                walk_coords=st["walk_coords"], by_tau=st["by_tau"].tolist(), by_stag=st["by_stag"].tolist(),
                by_zero=st["by_zero"].tolist(), step_pre_q=q(st["step_pre"]), step_post_q=q(st["step_post"]),
                clipped=st["clipped"], clipped_acc=st["clipped_acc"], rel_imp_med=float(np.median(st["rel_imp"]))
                if st["rel_imp"] else float("nan"), pdiv=_ckpt_series(st["pdiv"], budget) if st["pdiv"] else [],
                pinned=int(pin.sum()), err_unpinned=float(f(fixd[None])[0] - fstar))


# =================================================================== tuning on functions
def tune_functions(runs=10, D=30, N=30, budget=30000, n_jobs=-1, methods=None):
    """Each method chooses one of its four settings by the mean rank of the mean final value over the two
    tuning functions, 10 runs each (seeds 900 + r). Cost per method: 4 x 2 x 10 x 30,000 evaluations."""
    from scipy.stats import rankdata
    fs = make_tuning_functions(D)
    methods = methods or ["PSO", "PSO-LE", "GA", "FA", "GWO", "WOA", "HHO"]

    def one(an, cfg, fn, r):
        f, lb, ub = fs[fn]
        rngs = streams(900 + r)
        X0 = rngs[0].uniform(lb, ub, (N, D))
        ev = Evaluator(f, budget)
        if an == "PSO-LE":
            run_method(ev, lb, ub, X0, rngs, "PSO", dict(BASE, **cfg))
        else:
            run_method(ev, lb, ub, X0, rngs, "PSO" if an == "PSO" else an, cfg)
        assert ev.fe == budget
        return ev.best

    jobs = [(an, gi, fn, r) for an in methods for gi in range(4) for fn in fs for r in range(runs)]
    vals = Parallel(n_jobs=n_jobs)(delayed(one)(an, GRIDS[an][gi], fn, r) for an, gi, fn, r in jobs)
    res = {}
    for an in methods:
        means = np.zeros((4, len(fs)))
        for (a, gi, fn, r), v in zip(jobs, vals):
            if a == an:
                means[gi, list(fs).index(fn)] += v / runs
        rank = np.mean([rankdata(means[:, j]) for j in range(len(fs))], 0)
        best = int(np.argmin(rank))
        res[an] = dict(grid=GRIDS[an], means=means.tolist(), mean_rank=rank.tolist(), chosen=best)
        print("TUNE-F", an, [round(x, 2) for x in rank], "->", GRIDS[an][best], flush=True)
    return res


# =================================================================== function experiments
FACT_KEYS = [(w, c, wk) for w in ("lin", "const") for c in (2.0, 1.49445) for wk in ("off", "on")]


def _one_func(kind, setname, fname, alg, r, cfgs, le):
    fs, D = get_set(setname)
    f, lb, ub, fstar, o = fs[fname]
    N = 30
    budget = 1000 * D
    rngs = streams(2027 + r)
    X0 = rngs[0].uniform(lb, ub, (N, D))
    t0 = time.time()
    if kind == "main":
        a, p = cfgs[alg]
        ev = Evaluator(f, budget)
        run_method(ev, lb, ub, X0, rngs, a, p)
        assert ev.fe == budget, (alg, ev.fe)
    elif kind == "iter":                             # equal swarm updates: 999 updates, NFE free
        ev = Evaluator(f, 2 * budget)
        run_pso(ev, lb, ub, X0, rngs[1], rngs[2], **cfgs[alg][1], iter_cap=999)
        assert ev.stats["iters"] == 999
    else:                                            # factorial cell "w-c-walk"
        w, c, wk = alg.split("|")
        p = dict(w_mode=w, c=float(c), **(dict(elite_m=le["elite_m"], beta=le["beta"]) if wk == "on" else {}))
        ev = Evaluator(f, budget)
        run_pso(ev, lb, ub, X0, rngs[1], rngs[2], **p)
        assert ev.fe == budget
    out = dict(err=float(ev.best - fstar), nfe=ev.fe, sec=time.time() - t0, x0=float(X0.sum()))
    if kind == "main" or setname == "main" and kind == "iter":
        out["curve"] = (np.array(ev.curve) - fstar).tolist()
    if hasattr(ev, "stats"):
        out.update(_pso_summary(ev.stats, ev.budget if kind != "iter" else ev.fe, f, fstar, o, lb, ub))
    return out


def part_funcs(out, runs=30, n_jobs=-1, tune_runs=10, tune_budget=30000):
    t0 = time.time()
    tune = tune_functions(runs=tune_runs, budget=tune_budget, n_jobs=n_jobs)
    json.dump(tune, open(os.path.join(out, "tune_functions.json"), "w"), indent=1)
    tuned = {a: tune[a]["grid"][tune[a]["chosen"]] for a in tune}
    cfgs = configs(tuned)
    le = tuned["PSO-LE"]
    FUN = list(make_functions(30))
    jobs = [("main", "main", fn, a, r) for a in ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "PSO-base", "PSO-LE",
                                               "PSO-LE-fixed", "PSO-LE-gauss", "PSO-base-reflect", "PSO-LE-reflect"]
            for fn in FUN for r in range(runs)]
    for sn in ("shift1", "shift2", "D10", "D50", "rot"):
        for fn in get_set(sn)[0]:
            jobs += [("main", sn, fn, a, r) for a in ("PSO-base", "PSO-LE") for r in range(runs)]
    jobs += [("iter", "main", fn, a, r) for a in ("PSO-base", "PSO-LE") for fn in FUN for r in range(runs)]
    jobs += [("fact", "main", fn, f"{w}|{c}|{wk}", r) for (w, c, wk) in FACT_KEYS for fn in FUN for r in range(runs)]
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_func)(*j, cfgs, le) for j in jobs)
    agg = {}
    for (kind, sn, fn, a, r), x in zip(jobs, res):
        agg.setdefault(f"{kind}|{sn}|{fn}|{a}", []).append(x)
    json.dump(dict(tuned=tuned, configs={k: v[1] for k, v in cfgs.items()}, runs=agg),
              open(os.path.join(out, "functions.json"), "w"))
    for k, L in agg.items():
        if k.startswith("main|main"):
            print(f"F {k:38s} med {np.median([x['err'] for x in L]):.3e} mean {np.mean([x['err'] for x in L]):.3e}",
                  flush=True)
    print(f"FUNCS done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


# =================================================================== feature selection
# Ionosphere (UCI; OpenML data id 59, 351 x 34), embedded so that runs need no network access.
_IONO_MD5 = "6589f8d971259847e1e44c5fde51b2aa"
_IONO_NPZ = (
    "UEsDBBQAAAAIAAAAIQB5fxPkxqIAAHB1AQAFABQAWC5ucHkBABAAcHUBAAAAAADGogAAAAAAAOy9d3wUx9IuLAwmGEzOBkwywWAy"
    "2CQXweScTI4m2Jicc84555wzkoiSgJKQABEEyhFJK2lXq82ADQZs4E539XTbq6PP57z33vd+9/6sf5ZhZmdnenqqq5566qmtXft0"
    "6d4/m8cMj7lVR46a+sOUqk3KV202+puqNctXHT1xyrQpwycMnThl5Cj2/72nTB+l/ffUH4dPGqVtVqvfsG7N8vUbVK9Zfn75/+Lf"
    "Jx787xn81z71v//q9//ufP/p9n96vv/u+/1Pv/+/+/j/2fP9p/v/0+3/v37+33Kd/3z+93zqf/9d8/o/Pd//6ev5n73e/9V25X/3"
    "9v/p+ffP5z+f/3z+++/NP3///P3z98/fP3///P3z98/fP3///P2/+TdvQckKzeJdf+sff74oskpX504Y2nKP149NXNJfLvKi5ZPR"
    "UU5Y+nZH48HFt+LfnUf/tA5Mn9a/swGO12xdxpaqzlfrQ4V3r6absvzeg2JJpoq3nPr23/2e+/5Mxzu35Y/+0NgOM8c4ruYNSZf/"
    "X3lf8RsZNTJfR8MfwqbNqOfI8veuVbvUskopB6z5aH7FbluMmHZ8b1B5T5dbfPEMOk/uEzezjRPCe85uevsntd9aoXRiS7s10/k/"
    "blCoUbObJnx878rhEfuc8NuWuz+W7XMly/u9V+jn59U97sr9a0t3DnxWaLPczuVVf/njn41ye+KXPYePq2D7j+OmbMcaTZ6CTuDT"
    "6Jv0//j77p+LB878pfdKB5yI2nT9XrgJVj7N97XhFzP8zqZXkTgY4OdoNXW/CeK21bjxsI0Z/vBgF5AKhW8fXV8pOh5KTY0p/KKl"
    "Hc73KBCWkd8Gzff2OXj2fDp8VeHzX8d9n4KT708+Oc0zHDDyyd41vS0QG5F/YZdoO3Q5/Etpv+/ke4Bd6k0p/uqyOcs48V7Mgf6F"
    "Dzlhs3aVK2uFw0AvtB9o5pT7Vw9p6/U03AV/lGQX5CO/3/7pD5bWJUxAz9EGKXOKXmiXEi/3e7dt/t3Rpg5oXsD5OH78Q/n/eVLC"
    "7hb62QVFP3773YHKcdC8g+/oFyE2mFms54KejgR5XPqFL4xLD+jX/VT+/5cT233z1SwnFD5+M6BElTRI/zi23ckL6npXZK/Q3z+H"
    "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"
)


def _ionosphere():
    import base64
    import hashlib
    import io
    d = np.load(io.BytesIO(base64.b64decode(_IONO_NPZ)))
    X, y = d["X"].astype(float), d["y"].astype(str)
    assert hashlib.md5(X.tobytes() + y.astype("U1").tobytes()).hexdigest() == _IONO_MD5
    return X, y


def load_raw(name, split_seed):
    from sklearn import datasets
    from sklearn.model_selection import train_test_split
    if name == "Ionosphere":
        X, y = _ionosphere()
    elif name == "Synth":
        X, y = datasets.make_classification(n_samples=600, n_features=40, n_informative=8, random_state=7)
    else:
        X, y = {"BreastCancer": datasets.load_breast_cancer, "Wine": datasets.load_wine,
                "Digits": datasets.load_digits}[name](return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=split_seed)
    return Xtr.astype(float), Xte.astype(float), ytr, yte


def _scale(fit_X, *others):
    """StandardScaler fitted on fit_X only (per feature, so column subsets equal a refitted pipeline)."""
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(fit_X)
    return [sc.transform(fit_X)] + [sc.transform(o) for o in others]


class FSObjective:
    """F(S) = 0.99 (1 - Acc_CV(S)) + 0.01 |S| / d, F(empty) = 1. Acc_CV: 5-fold x 2-repeat stratified CV of
    StandardScaler + 5-NN on the training part, the scaler refitted inside every internal fold, folds fixed.
    Results are cached per run; every request counts toward the budget."""

    def __init__(self, Xtr, ytr, seed=42):
        from sklearn.model_selection import RepeatedStratifiedKFold
        self.d = Xtr.shape[1]
        self.folds = []
        for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=2, random_state=seed).split(Xtr, ytr):
            A, B = _scale(Xtr[a], Xtr[b])
            self.folds.append((A, B, ytr[a], ytr[b]))
        self.cache = {}
        self.req = self.hits = self.empty = self.fits = 0

    def cost_mask(self, m):
        from sklearn.neighbors import KNeighborsClassifier
        m = np.asarray(m, bool)
        self.req += 1
        key = np.packbits(m).tobytes()
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        if not m.any():
            self.empty += 1
            c = 1.0
        else:
            self.fits += len(self.folds)
            acc = np.mean([KNeighborsClassifier(5).fit(A[:, m], ya).score(B[:, m], yb) for A, B, ya, yb in self.folds])
            c = 0.99 * (1 - acc) + 0.01 * m.sum() / self.d
        self.cache[key] = c
        return c

    def __call__(self, X):
        return np.array([self.cost_mask(x > 0.5) for x in X])

    def counts(self):
        uniq = sum(1 for k in self.cache if np.unpackbits(np.frombuffer(k, np.uint8)).any())
        return dict(requests=self.req, cache_hits=self.hits, empty_requests=self.empty, unique_nonempty=uniq,
                    classifier_fits=self.fits)


def test_accuracy(Xtr, ytr, Xte, yte, m):
    from sklearn.neighbors import KNeighborsClassifier
    if m.sum() == 0:
        return float("nan")
    A, B = _scale(Xtr[:, m], Xte[:, m])
    return float(KNeighborsClassifier(5).fit(A, ytr).score(B, yte))


def run_bhho(obj, budget, U0, rng, beta=1.5, ls=0.01):
    """Binary HHO for feature selection: positions in [-1, 1] start at 2 U0 - 1 and masks at U0 > 0.5, the same
    initial subsets as the continuous methods; each candidate flips the hawk's bits with probability |tanh(x)|."""
    N, d = U0.shape
    lb, ub = -1.0, 1.0
    X = 2 * U0 - 1
    M = U0 > 0.5
    ev = Evaluator(lambda Ms: np.array([obj.cost_mask(m) for m in Ms]), budget)
    F = ev(M)
    flip = lambda x, m: np.where(rng.random(d) < np.abs(np.tanh(x)), ~m, m)
    g = int(np.argmin(F)); R, FR = X[g].copy(), F[g]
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
                z = np.clip(c + rng.random(d) * ls * levy(d, rng, beta), lb, ub)
                mz = flip(z, M[i]); fz = ev(mz[None])[0]
                if fz < F[i]:
                    X[i], M[i], F[i] = z, mz, fz
        g = int(np.argmin(F))
        if F[g] < FR:
            R, FR = X[g].copy(), F[g]
    return ev


def fs_run(obj, alg, params, rngs, budget=1000, N=20):
    """One feature-selection run; returns (Evaluator, mask). Continuous methods search [0, 1]^d, x_j > 0.5."""
    U0 = rngs[0].random((N, obj.d))
    if alg == "BHHO":
        ev = run_bhho(obj, budget, U0, rngs[1], **params)
        return ev, np.asarray(ev.best_x, bool)
    ev = Evaluator(obj, budget)
    if alg == "Random":
        ev(U0)
        while not ev.done:
            ev(rngs[1].random((N, obj.d)))
    else:
        run_method(ev, 0.0, 1.0, U0, rngs, alg, params)
    return ev, ev.best_x > 0.5


def tune_fs(runs=5, N=20, budget=1000, n_jobs=-1, methods=None):
    """Each method chooses one of its four settings by the mean final CV fitness on Ionosphere and a synthetic
    set (training part of split 42; the test part is never used), 5 runs each (seeds 900 + r)."""
    data = {ds: load_raw(ds, 42) for ds in ("Ionosphere", "Synth")}
    methods = methods or ["PSO", "PSO-LE", "GA", "FA", "GWO", "WOA", "HHO", "BHHO"]

    def one(an, cfg, ds, r):
        Xtr, _, ytr, _ = data[ds]
        obj = FSObjective(Xtr, ytr)
        a, p = ("PSO", dict(BASE, **cfg)) if an == "PSO-LE" else (an, cfg)
        ev, _ = fs_run(obj, a, p, streams(900 + r), budget, N)
        assert ev.fe == budget
        return ev.best

    jobs = [(an, gi, ds, r) for an in methods for gi in range(4) for ds in data for r in range(runs)]
    vals = Parallel(n_jobs=n_jobs)(delayed(one)(an, GRIDS[an][gi], ds, r) for an, gi, ds, r in jobs)
    res = {}
    for an in methods:
        means = np.zeros((4, 2))
        for (a, gi, ds, r), v in zip(jobs, vals):
            if a == an:
                means[gi, list(data).index(ds)] += v / runs
        score = means.mean(1)
        best = int(np.argmin(score))
        res[an] = dict(grid=GRIDS[an], mean_cost=means.tolist(), score=score.tolist(), chosen=best)
        print("TUNE-FS", an, [round(x, 4) for x in score], "->", GRIDS[an][best], flush=True)
    return res


FS_METHODS = ["PSO", "GA", "FA", "GWO", "WOA", "HHO", "BHHO", "PSO-base", "PSO-LE", "PSO-LE-fixed", "PSO-LE-gauss",
              "Random"]


def _one_fs(ds, split, alg, r, cfgs, budget=1000, N=20):
    Xtr, Xte, ytr, yte = load_raw(ds, 1000 + split)
    obj = FSObjective(Xtr, ytr)
    t0 = time.time()
    extra = {}
    if alg in ("SFS", "MI", "Exhaustive"):
        m, cost, extra = _reference(obj, Xtr, ytr, alg, budget)
    else:
        a, p = cfgs.get(alg, ("Random", {}))
        ev, m = fs_run(obj, a, p, streams(2027 + r), budget, N)
        assert ev.fe == budget, (alg, ev.fe)
        cost = float(ev.best)
        if hasattr(ev, "stats"):
            st = ev.stats
            extra = dict(iters=st["iters"], attempts=st["attempts"], accepted=st["accepted"],
                         by_zero=st["by_zero"].tolist(), zero=st["zero"], walk_coords=st["walk_coords"])
        extra["curve"] = list(map(float, ev.curve))
    return dict(cost=cost, test_acc=test_accuracy(Xtr, ytr, Xte, yte, m), n_feat=int(m.sum()),
                sec=time.time() - t0, mask=np.flatnonzero(m).tolist(), **obj.counts(), **extra)


def _reference(obj, Xtr, ytr, alg, budget):
    d = obj.d
    if alg == "SFS":                                 # sequential forward selection on F, at most B requests
        S = np.zeros(d, bool); cost = 1.0; used = 0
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
        return S, float(cost), dict(nfe=used)
    if alg == "MI":                                  # mutual-information ranking, best top-k set under F
        from sklearn.feature_selection import mutual_info_classif
        A, = _scale(Xtr)
        order = np.argsort(-mutual_info_classif(A, ytr, random_state=0), kind="stable")
        best = (np.inf, None)
        for k in range(1, d + 1):
            T = np.zeros(d, bool); T[order[:k]] = True
            ck = obj.cost_mask(T)
            if ck < best[0]:
                best = (ck, T)
        return best[1], float(best[0]), dict(nfe=d)
    bestc, bestm, allc = np.inf, None, []            # exhaustive (Wine only)
    for i in range(1, 2 ** d):
        T = np.array([(i >> j) & 1 for j in range(d)], bool)
        ci = obj.cost_mask(T); allc.append(ci)
        if ci < bestc - 1e-15 or (abs(ci - bestc) <= 1e-15 and T.sum() < bestm.sum()):
            bestc, bestm = ci, T
    return bestm, float(bestc), dict(nfe=2 ** d - 1, n_opt=int(np.sum(np.abs(np.array(allc) - bestc) <= 1e-12)))


def part_fs(out, datasets, splits=10, runs=5, n_jobs=-1, tune_runs=5):
    t0 = time.time()
    tune = tune_fs(runs=tune_runs, n_jobs=n_jobs)
    tag = "_".join(datasets)
    json.dump(tune, open(os.path.join(out, f"tune_fs_{tag}.json"), "w"), indent=1)
    tuned = {a: tune[a]["grid"][tune[a]["chosen"]] for a in tune}
    cfgs = configs(tuned)
    jobs = []
    for ds in datasets:
        for s in range(splits):
            jobs += [(ds, s, a, r) for a in FS_METHODS for r in range(runs)]
            jobs += [(ds, s, "SFS", 0), (ds, s, "MI", 0)]
            if ds == "Wine":
                jobs.append((ds, s, "Exhaustive", 0))
    res = Parallel(n_jobs=n_jobs, verbose=0)(delayed(_one_fs)(*j, cfgs) for j in jobs)
    outd = {}
    for (ds, s, a, r), x in zip(jobs, res):
        outd.setdefault(f"{ds}|{a}", []).append(dict(split=s, run=r, **x))
    for ds in datasets:                              # all features, per split
        full = []
        for s in range(splits):
            Xtr, Xte, ytr, yte = load_raw(ds, 1000 + s)
            full.append(dict(split=s, run=0, test_acc=test_accuracy(Xtr, ytr, Xte, yte, np.ones(Xtr.shape[1], bool)),
                             n_feat=Xtr.shape[1]))
        outd[f"{ds}|ALL"] = full
    for ds in datasets:                              # sequential timing, split 0, runs 0..4, one core
        for a in FS_METHODS:
            outd[f"{ds}|{a}|seqtime"] = [_one_fs(ds, 0, a, r, cfgs)["sec"] for r in range(runs)]
    json.dump(dict(tuned=tuned, configs={k: v[1] for k, v in cfgs.items()}, runs=outd),
              open(os.path.join(out, f"fs_{tag}.json"), "w"))
    for k, L in outd.items():
        if not k.endswith("seqtime") and not k.endswith("ALL"):
            print(f"FS {k:24s} acc {np.nanmean([x['test_acc'] for x in L]):.4f} cost {np.mean([x['cost'] for x in L]):.4f} "
                  f"k {np.mean([x['n_feat'] for x in L]):.1f}", flush=True)
    print(f"FS done in {time.time() - t0:.0f}s, {len(jobs)} runs", flush=True)


def env_info(out):
    import sklearn, scipy, joblib
    info = dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                sklearn=sklearn.__version__, joblib=joblib.__version__, cpus=os.cpu_count(),
                machine=platform.machine(), gauss_sigma={b: gauss_sigma(b) for b in (1.3, 1.5)})
    json.dump(info, open(os.path.join(out, "env.json"), "w"), indent=1)
    print("ENV", info, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--part", default="funcs")
    ap.add_argument("--datasets", default="Wine,BreastCancer")
    ap.add_argument("--n_jobs", type=int, default=-1)
    a, _ = ap.parse_known_args()
    os.makedirs(a.out, exist_ok=True)
    env_info(a.out)
    if a.part == "funcs":
        part_funcs(a.out, n_jobs=a.n_jobs)
    else:
        part_fs(a.out, a.datasets.split(","), n_jobs=a.n_jobs)
