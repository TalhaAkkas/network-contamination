#!/usr/bin/env python3
"""
checks_v06.py -- numerical checks and the global sensitivity analysis added in manuscript v0.6.

Usage: python3 checks_v06.py <output folder>
Writes
  checks_partial_loss.csv   Remark on partially lost transfers: the completion probability
                            exp(-tau (eps (1-kappa) + psi_kappa(theta delta))) against Monte Carlo
  checks_ordering.txt       the ordering of the basic reproduction numbers of the transfer mechanics and the
                            bound of the conserved sending rate, evaluated on the sample below
  gsa_prcc.csv              partial rank correlation of R0 with the four dimensionless groups, per mechanics
  gsa_summary.csv           share of the sample that is supercritical, per mechanics, and the share in which the
                            classification depends on the mechanics
The sample is a Latin hypercube of 20,000 points, log-uniform in
  beta/delta in [1, 100],  delta*tau in [0.001, 3],  eps*tau in [0.001, 3],  nu/delta in [0.1, 100];
the ranges are illustrative choices. All copy times are fixed. Needs Python 3.9+ and NumPy only.
"""
import csv
import math
import os
import sys

import numpy as np

OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)


# ---------------------------------------------------------------------------------------------
# closed forms for a fixed copy time (delta = 1 without loss of generality)
# ---------------------------------------------------------------------------------------------
def r0_all(b, x, y, n):
    """b = beta/delta, x = delta*tau, y = eps*tau, n = nu/delta. Returns a dict of R0 per mechanics."""
    c = np.exp(-(y + x))
    bb = y * (1 - c) / (y + x)
    a = b / (b + 1)
    return {
        "self-contained, resumable or not interrupted": b * np.ones_like(x),
        "self-contained, lost": b * np.exp(-y),
        "source-dependent, resumable": b * np.exp(-x * (1 + (y / x) / (n + 1))),
        "source-dependent, lost": b * c,
        "serial, source-dependent, lost": a * c / (1 - a * (bb + c)),
    }


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(rows[0].keys()))
        for d in rows:
            w.writerow(list(d.values()))


# ---------------------------------------------------------------------------------------------
# 1. partially lost transfers
# ---------------------------------------------------------------------------------------------
rng = np.random.default_rng(20261225)
N = 400000
rows = []
for theta in (0, 1):
    for kappa in (0.0, 0.3, 0.7, 1.0):
        for (delta, eps, tau, nu) in ((0.04, 0.5, 1.6, 0.25), (0.3, 0.2, 2.0, 1.0)):
            psi = theta * delta * (1 + kappa * eps / (nu + theta * delta))
            p_formula = math.exp(-tau * (eps * (1 - kappa) + psi))
            fatal = rng.poisson((1 - kappa) * eps * tau, N) > 0
            npause = rng.poisson(kappa * eps * tau, N)
            pause = rng.gamma(np.maximum(npause, 1), 1 / nu) * (npause > 0)
            ok = ~fatal
            if theta:
                ok &= rng.exponential(1 / delta, N) > tau + pause
            p_mc = ok.mean()
            se = math.sqrt(p_mc * (1 - p_mc) / N)
            rows.append(dict(theta=theta, kappa=kappa, delta=delta, eps=eps, tau=tau, nu=nu, p_formula=p_formula,
                             p_mc=p_mc, se=se, z=(p_mc - p_formula) / se if se > 0 else 0.0))
write_csv(os.path.join(OUT, "checks_partial_loss.csv"), rows)
zs = np.array([d["z"] for d in rows])
print(f"partial loss: {len(rows)} cases, max |z| = {np.abs(zs).max():.2f}, |z| > 3 in {(np.abs(zs) > 3).sum()}")

# ---------------------------------------------------------------------------------------------
# 2. Latin hypercube sample
# ---------------------------------------------------------------------------------------------
NS = 20000
RANGES = {"beta/delta": (1.0, 100.0), "delta*tau": (1e-3, 3.0), "eps*tau": (1e-3, 3.0), "nu/delta": (0.1, 100.0)}
U = np.empty((NS, 4))
for j in range(4):
    U[:, j] = (rng.permutation(NS) + rng.random(NS)) / NS
X = np.empty_like(U)
for j, (lo, hi) in enumerate(RANGES.values()):
    X[:, j] = np.exp(math.log(lo) + U[:, j] * (math.log(hi) - math.log(lo)))
b, x, y, n = X.T
R = r0_all(b, x, y, n)
names = list(R)

# ordering of the mechanics and the bound of the conserved sending rate
tol = 1e-12
chk = {
    "serial <= source-dependent, lost": np.all(R[names[4]] <= R[names[3]] * (1 + tol)),
    "source-dependent, lost <= self-contained, lost": np.all(R[names[3]] <= R[names[1]] * (1 + tol)),
    "source-dependent, lost <= source-dependent, resumable": np.all(R[names[3]] <= R[names[2]] * (1 + tol)),
    "self-contained, lost <= beta/delta": np.all(R[names[1]] <= R[names[0]] * (1 + tol)),
    "source-dependent, resumable <= beta/delta": np.all(R[names[2]] <= R[names[0]] * (1 + tol)),
    "serial <= 1/(exp(delta*tau)-1)": np.all(R[names[4]] <= 1 / np.expm1(x) * (1 + tol)),
    "serial subcritical whenever delta*tau >= ln 2": np.all(R[names[4]][x >= math.log(2)] < 1),
}
with open(os.path.join(OUT, "checks_ordering.txt"), "w") as f:
    f.write(f"sample {NS}\n")
    for k, v in chk.items():
        f.write(f"{'holds' if v else 'VIOLATED'}\t{k}\n")
        print(("holds    " if v else "VIOLATED ") + k)
    f.write(f"points with delta*tau >= ln 2\t{int((x >= math.log(2)).sum())}\n")


def ranks(v):
    r = np.empty(len(v))
    r[np.argsort(v, kind="stable")] = np.arange(len(v))
    return r


def prcc(Xr, yr):
    """Partial rank correlation of y with each column of X, the other columns removed by linear regression
    on the ranks."""
    out = []
    for j in range(Xr.shape[1]):
        A = np.column_stack([np.ones(len(yr)), np.delete(Xr, j, 1)])
        ex = Xr[:, j] - A @ np.linalg.lstsq(A, Xr[:, j], rcond=None)[0]
        ey = yr - A @ np.linalg.lstsq(A, yr, rcond=None)[0]
        out.append(float(ex @ ey / math.sqrt((ex @ ex) * (ey @ ey))))
    return out


Xr = np.column_stack([ranks(X[:, j]) for j in range(4)])
prows, srows = [], []
sup = {k: v > 1 for k, v in R.items()}
for k in names:
    used = [0] if k == names[0] else [0, 2] if k == names[1] else [0, 1, 2, 3] if k == names[2] else [0, 1, 2]
    pc = prcc(Xr[:, used], ranks(R[k])) if len(used) > 1 else [1.0]
    d = dict(mechanics=k)
    for j, g in enumerate(RANGES):
        d[g] = pc[used.index(j)] if j in used else float("nan")
    prows.append(d)
    srows.append(dict(mechanics=k, share_supercritical=float(sup[k].mean()), median_R0=float(np.median(R[k]))))
write_csv(os.path.join(OUT, "gsa_prcc.csv"), prows)
dep = sup[names[0]] & ~sup[names[4]]
srows.append(dict(mechanics="classification depends on the mechanics (largest R0 > 1 >= smallest R0)",
                  share_supercritical=float(dep.mean()), median_R0=float("nan")))
srows.append(dict(mechanics="supercritical under every mechanics", share_supercritical=float(sup[names[4]].mean()),
                  median_R0=float("nan")))
write_csv(os.path.join(OUT, "gsa_summary.csv"), srows)
for d in prows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()})
for d in srows:
    print(d["mechanics"], round(d["share_supercritical"], 3), d["median_R0"])
with open(os.path.join(OUT, "checks_v06_summary.txt"), "w") as f:
    f.write(f"partial_cases {len(rows)}\npartial_max_abs_z {np.abs(zs).max():.1f}\npartial_abs_z_gt_3 {int((np.abs(zs) > 3).sum())}\n")
    f.write(f"gsa_sample {NS}\nordering_violations {sum(not v for v in chk.values())}\n")
print("checks_v06 done")
