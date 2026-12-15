#!/usr/bin/env python3
"""
checks_v04.py -- numerical checks of the closed forms of the manuscript (v0.4).

  A  Monte Carlo of one contaminated host in a susceptible pool against the closed forms of
     Theorems 4, 5 and 6 and of Equation (25) (serial sources, several types of network).
  B  The simulation code against itself: completed copies counted in isolated-network runs against
     the product (attempts) x (pair success) that defines R* in the code, for mechanics M0, M1, M2.
  C  Endemic equilibrium: numerical integration of Equations (1)-(4) from many initial states.

Usage: python3 checks_v04.py <output folder> [model folder]
Writes checks_formulas.csv and checks_endemic.csv. Needs NumPy and SciPy. All seeds are fixed.
"""
import csv
import math
import os
import sys

import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
OUT = sys.argv[1] if len(sys.argv) > 1 else "sim_out_v04"
MODEL = sys.argv[2] if len(sys.argv) > 2 else os.path.normpath(os.path.join(HERE, "..", "..", "model"))
os.makedirs(OUT, exist_ok=True)
rows = []


def record(group, case, mc, se, formula, extra=""):
    z = (mc - formula) / se if se > 0 else float("nan")
    rows.append(dict(group=group, case=case, monte_carlo=mc, standard_error=se, closed_form=formula, z=z, note=extra))
    print(f"{group:28s} {case:44s} MC {mc:9.4f} +- {se:6.4f}   formula {formula:9.4f}   z {z:6.2f}  {extra}")


# ------------------------------------------------------------------ A: one host, single type
def lam_res(s, tau, eps, nu):
    """Transform of the elapsed time of a resumable transfer with fixed copy time."""
    return math.exp(-s * tau - eps * tau * s / (nu + s))


def mc_parallel(rng, beta, delta, eps, tau, theta, nu=None, n=40000):
    """Offspring of one host with parallel sources and a fixed copy time."""
    cnt = np.zeros(n)
    L = rng.exponential(1 / delta, n)
    for h in range(n):
        m = rng.poisson(beta * L[h])
        if m == 0:
            continue
        s = rng.uniform(0, L[h], m)
        if nu is None:                                  # interrupted transfers are lost
            ok = rng.exponential(1 / eps, m) > tau if eps > 0 else np.ones(m, bool)
            T = np.full(m, tau)
        else:                                           # interrupted transfers pause and resume
            k = rng.poisson(eps * tau, m)
            T = tau + rng.gamma(np.maximum(k, 1), 1 / nu) * (k > 0)
            ok = np.ones(m, bool)
        if theta:
            ok &= s + T <= L[h]
        cnt[h] = ok.sum()
    return cnt.mean(), cnt.std(ddof=1) / math.sqrt(n)


def mc_serial(rng, beta, delta, eps, tau, nu=None, n=60000):
    """Offspring of one host that sends one copy at a time (source-dependent transfers)."""
    cnt = np.zeros(n)
    L = rng.exponential(1 / delta, n)
    for h in range(n):
        t, c, l = 0.0, 0, L[h]
        while True:
            t += rng.exponential(1 / beta)
            if t >= l:
                break
            if nu is None:
                ti = rng.exponential(1 / eps) if eps > 0 else math.inf
                d = min(ti, tau)
                if t + d > l:
                    break
                t += d
                c += ti >= tau
            else:
                k = rng.poisson(eps * tau)
                d = tau + (rng.gamma(k, 1 / nu) if k > 0 else 0.0)
                if t + d > l:
                    break
                t += d
                c += 1
        cnt[h] = c
    return cnt.mean(), cnt.std(ddof=1) / math.sqrt(n)


def part_a():
    rng = np.random.default_rng(20261215)
    for beta, delta, eps, tau in [(2, .1, .5, 1.5), (1, .05, .2, 6), (3, .2, 0, 2)]:
        for theta in (0, 1):
            m, se = mc_parallel(rng, beta, delta, eps, tau, theta)
            record("Theorem 4, fixed copy time", f"beta={beta} delta={delta} eps={eps} tau={tau} theta={theta}",
                   m, se, beta / delta * math.exp(-(eps + theta * delta) * tau))
    for beta, delta, eps, nu, tau in [(2, .1, .5, .25, 1.5), (1, .05, .2, 1.0, 6), (3, .2, 1.0, .5, 2)]:
        m, se = mc_parallel(rng, beta, delta, eps, tau, 1, nu)
        record("Theorem 5, source-dependent", f"beta={beta} delta={delta} eps={eps} nu={nu} tau={tau}", m, se,
               beta / delta * lam_res(delta, tau, eps, nu))
    m, se = mc_parallel(rng, 2, .1, .5, 1.5, 0, .25)
    record("Theorem 5, self-contained", "beta=2 delta=0.1 eps=0.5 nu=0.25 tau=1.5", m, se, 20.0)
    for beta, delta, eps, tau in [(2, .1, .5, 1.5), (5, .05, 0, 10), (50, .1, .2, 3), (1, .3, 0, 4), (500, .1, 0, 3)]:
        m, se = mc_serial(rng, beta, delta, eps, tau)
        a = beta / (beta + delta)
        c = math.exp(-(eps + delta) * tau)
        b = eps / (eps + delta) * (1 - c)
        bound = 1 / math.expm1(delta * tau)
        record("Theorem 6(ii), serial", f"beta={beta} delta={delta} eps={eps} tau={tau}", m, se, a * c / (1 - a * (b + c)),
               f"bound {bound:.4f}; MC below bound: {m <= bound}")
    for beta, delta, eps, nu, tau in [(2, .1, .5, .25, 1.5), (50, .1, .2, .5, 3)]:
        m, se = mc_serial(rng, beta, delta, eps, tau, nu)
        g = beta / (beta + delta) * lam_res(delta, tau, eps, nu)
        bound = 1 / math.expm1(delta * tau)
        record("Serial and resumable", f"beta={beta} delta={delta} eps={eps} nu={nu} tau={tau}", m, se, g / (1 - g),
               f"bound {bound:.4f}; MC below bound: {m <= bound}")
    # Equation (25): three types of network, serial sources
    a = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.4], [0.05, 0.1, 0.02]])       # transfer starts per unit time
    eps = np.array([[0.02, 0.5, 0.5], [0.05, 0.02, 0.05], [0.2, 0.2, 0.02]])
    tau = np.array([[0.6, 1.5, 12.0], [1.6, 0.9, 12.0], [12.0, 12.0, 1.4]])
    delta = np.array([1 / 8, 1 / 40, 1 / 24])
    bi = a.sum(1)
    al = bi / (bi + delta)
    c = np.exp(-(eps + delta[:, None]) * tau)
    b = eps / (eps + delta[:, None]) * (1 - c)
    Mser = al[:, None] * a * c / (bi - al * (a * (b + c)).sum(1))[:, None]
    n = 60000
    for i in range(3):
        cnt = np.zeros((n, 3))
        L = rng.exponential(1 / delta[i], n)
        cum = np.cumsum(a[i]) / bi[i]
        for h in range(n):
            t, l = 0.0, L[h]
            while True:
                t += rng.exponential(1 / bi[i])
                if t >= l:
                    break
                j = int(np.searchsorted(cum, rng.random()))
                ti = rng.exponential(1 / eps[i, j])
                d = min(ti, tau[i, j])
                if t + d > l:
                    break
                t += d
                if ti >= tau[i, j]:
                    cnt[h, j] += 1
        for j in range(3):
            record("Equation (25), three types", f"copies from type {i + 1} into type {j + 1}", cnt[:, j].mean(),
                   cnt[:, j].std(ddof=1) / math.sqrt(n), Mser[i, j])


# ------------------------------------------------------------------ B: the simulation code against itself
def part_b():
    import netcontam2 as n2
    for label, kw in (("baseline", {}), ("m_delta=3, eta=0.02", dict(m_delta=3.0, eta=0.02))):
        sc = n2.build2(MODEL, **kw)
        o = sc["o"]
        for m in ("M0", "M1", "M2"):
            mech = n2.MECH[m]
            S = n2.pair_success(sc, mech)[o].sum()
            res = [n2.isolated2(sc, o, 4000000 + k, mech["src_dep"], mech["serial"]) for k in range(3000)]
            B = np.array([r[0] for r in res], float)
            cop = np.array([r[3].sum() for r in res], float)
            d = cop - B * S                                # paired difference; its mean is zero if the product is exact
            record("Copies = attempts x success", f"{label}, {m}, origin network", cop.mean(), d.std(ddof=1) / math.sqrt(len(d)),
                   B.mean() * S, "z from paired differences")


# ------------------------------------------------------------------ C: endemic equilibrium
def part_c(n_sets=200, n_init=8):
    rng = np.random.default_rng(42)
    out, worst, n_ok, n_all = [], 0.0, 0, 0
    for k in range(n_sets):
        delta = 1.0
        sigma = 10 ** rng.uniform(-1, 1)
        eps = 0.0 if rng.random() < 0.2 else 10 ** rng.uniform(-1.5, 0.7)
        omega = 10 ** rng.uniform(-2, 1)
        R0 = 1 + 10 ** rng.uniform(-1.3, 1.3)
        beta = R0 * delta * (sigma + eps) / sigma

        def f(t, y):
            S, E, C, R = y
            return [-beta * S * C + eps * E + omega * R, beta * S * C - (sigma + eps) * E, sigma * E - delta * C,
                    delta * C - omega * R]
        Cs = (1 - 1 / R0) / (1 + delta / sigma + delta / omega)
        star = np.array([1 / R0, delta * Cs / sigma, Cs, delta * Cs / omega])
        phi, kap = beta * Cs, sigma + eps
        J = np.array([[-phi - kap, delta * kap / sigma - phi, -phi], [sigma, -delta, 0.0], [0.0, delta, -omega]])
        rate = -np.max(np.linalg.eigvals(J).real)
        r_grow = 0.5 * (-(kap + delta) + math.sqrt((kap - delta) ** 2 + 4 * beta * sigma))
        T = 45 / rate + 40 / r_grow
        dmax = 0.0
        for q in range(n_init):
            y0 = rng.dirichlet(np.ones(4)) if q else np.array([1 - 1e-6, 0.0, 1e-6, 0.0])
            sol = solve_ivp(f, (0, T), y0, method="LSODA", rtol=1e-10, atol=1e-13)
            d = float(np.max(np.abs(sol.y[:, -1] - star)))
            dmax = max(dmax, d)
            n_all += 1
            n_ok += d < 1e-6
        worst = max(worst, dmax)
        out.append(dict(set=k, R0=R0, beta=beta, sigma=sigma, eps_theta=eps, delta=delta, omega=omega, decay_rate=rate,
                        horizon=T, initial_states=n_init, max_distance=dmax))
    print(f"endemic equilibrium: {n_ok} of {n_all} solutions within 1e-6 of the equilibrium; largest distance {worst:.2e}")
    return out, n_ok, n_all, worst


def write_csv(path, rws):
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(rws[0].keys()))
        for d in rws:
            w.writerow(list(d.values()))


if __name__ == "__main__":
    part_a()
    part_b()
    write_csv(os.path.join(OUT, "checks_formulas.csv"), rows)
    z = np.array([abs(d["z"]) for d in rows if np.isfinite(d["z"])])
    print(f"formula checks: {len(rows)} cases; |z| > 3 in {int((z > 3).sum())}; largest |z| {z.max():.2f}")
    end, n_ok, n_all, worst = part_c()
    write_csv(os.path.join(OUT, "checks_endemic.csv"), end)
    with open(os.path.join(OUT, "checks_summary.txt"), "w") as fh:
        fh.write(f"formula_cases {len(rows)}\nformula_abs_z_gt_3 {int((z > 3).sum())}\nformula_max_abs_z {z.max():.2f}\n"
                 f"endemic_sets {len(end)}\nendemic_solutions {n_all}\nendemic_converged {n_ok}\nendemic_max_distance {worst:.3e}\n")
