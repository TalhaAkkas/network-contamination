#!/usr/bin/env python3
"""
figures_v03.py -- figures added in manuscript v0.3.

  fig_growth_rate_v03.png   closed forms of Theorems 4 and 6 (no simulation data)
  fig_bandwidth_v03.png     bandwidth experiment under four transfer mechanics
                            (needs bandwidth_summary.csv and analytic_mech_bandwidth.csv)

Usage: python3 figures_v03.py [folder with the csv files] [folder for the figures] [tag, default v03]
Needs NumPy, SciPy and Matplotlib.
"""
import csv
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.special import lambertw

PURPLE = ["#9e9ac8", "#756bb1", "#54278f", "#2d004b"]      # light to dark
TEAL = "#1b9e77"
GREY = "#7f7f7f"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
        "axes.titlelocation": "left", "axes.titleweight": "regular", "savefig.dpi": 400,
        "savefig.bbox": "tight", "pdf.fonttype": 42, "lines.linewidth": 1.6,
    })


def letter(ax, s, dx=-0.17, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom", ha="left")


def fig_growth(path):
    """(a) r*tau against beta*tau for eps = delta = 0; (b) R0 against delta*tau for beta/delta = 20."""
    style()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    x = np.logspace(-1, 3, 200)
    r_exp = 0.5 * (-1 + np.sqrt(1 + 4 * x))
    r_fix = np.real(lambertw(x))
    r_gam = np.array([brentq(lambda r: bt * (4 / (4 + r)) ** 4 - r, 1e-9, bt) for bt in x])
    r_ser = np.array([brentq(lambda r: bt * math.exp(-r) - (bt + r) / 2, 0.0, math.log(2)) for bt in x])
    a.loglog(x, r_exp, color=PURPLE[0], label="Parallel, exponential copy time")
    a.loglog(x, r_gam, color=PURPLE[1], label="Parallel, gamma copy time (shape 4)")
    a.loglog(x, r_fix, color=PURPLE[3], label="Parallel, fixed copy time")
    a.loglog(x, r_ser, color=TEAL, lw=2.2, label="Serial, fixed copy time")
    a.axhline(math.log(2), color=GREY, lw=0.8, ls="--")
    a.text(0.12, math.log(2) * 1.12, "ln 2", fontsize=8, color=GREY, va="bottom")
    a.set_xlabel(r"Attempt rate $\times$ mean copy time, $\beta\tau_c$")
    a.set_ylabel(r"Growth rate $\times$ mean copy time, $r\tau_c$")
    a.set_xticks([0.1, 1, 10, 100, 1000], ["0.1", "1", "10", "100", "1k"])
    a.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    a.set_ylim(0.07, 45)
    a.set_title("Serial copying caps the growth rate")
    a.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=1, handlelength=1.8, fontsize=7)
    letter(a, "a")

    d = np.linspace(0.02, 3.2, 300)
    R = 20.0
    b.semilogy(d, np.full_like(d, R), color=PURPLE[0], label="Self-contained, no interruption")
    lo = 0.03
    y = R * np.exp(-2 * d)
    b.semilogy(d[y > lo], y[y > lo], color=PURPLE[0], ls="--", label=r"Self-contained, $\varepsilon=2\delta$")
    b.semilogy(d, R * np.exp(-d), color=PURPLE[3], label="Source-dependent, no interruption")
    y = R * np.exp(-3 * d)
    b.semilogy(d[y > lo], y[y > lo], color=PURPLE[3], ls="--", label=r"Source-dependent, $\varepsilon=2\delta$")
    aa = R / (R + 1)
    b.semilogy(d, aa * np.exp(-d) / (1 - aa * np.exp(-d)), color=TEAL, lw=2.2, label="Serial, no interruption")
    y = 1 / np.expm1(d)
    b.semilogy(d[y < 55], y[y < 55], color="k", lw=0.9, ls=":", label="Bound, conserved sending rate")
    b.axhline(1, color=GREY, lw=0.8, ls="--")
    b.set_ylim(lo, 60)
    b.set_xlim(0, 3.2)
    b.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    b.set_xlabel(r"Remediation rate $\times$ copy time, $\delta\tau_c$")
    b.set_ylabel(r"Basic reproduction number $R_0$")
    b.set_title("Copy time and the threshold")
    b.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.2), ncol=1, handlelength=1.8, fontsize=7)
    letter(b, "b")
    fig.subplots_adjust(wspace=0.32)
    fig.savefig(path)
    return fig


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig_bandwidth(out_dir, path):
    style()
    S = read(os.path.join(out_dir, "bandwidth_summary.csv"))
    A = read(os.path.join(out_dir, "analytic_mech_bandwidth.csv"))
    etas = [0.2, 0.05, 0.02, 0.01]
    mechs = ["M0", "M1", "M2", "M3"]
    names = {"M0": "M0  self-contained, parallel", "M1": "M1  source-dependent, parallel",
             "M2": "M2  source-dependent, serial", "M3": "M3  serial, shared links",
             "M1r": "M1 with resumable transfers"}
    col = dict(zip(mechs, PURPLE))
    mark = {"M0": "o", "M1": "s", "M2": "^", "M3": "D", "M1r": "s"}

    def get(rows, mech, me, eta, key):
        for d in rows:
            if d["mech"] == mech and float(d["m_eps"]) == me and float(d["eta"]) == eta and float(d["m_delta"]) == 3.0:
                return float(d[key]) if d[key] not in ("", "nan") else float("nan")
        return float("nan")

    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.9))
    xs = np.arange(len(etas))
    for ax, me, title in ((axs[0], 0.0, "No interruption"), (axs[1], 1.0, "Baseline interruption")):
        ms = mechs + (["M1r"] if me == 1.0 else [])
        for k, m in enumerate(ms):
            p = np.array([get(S, m, me, e, "p_large12") for e in etas])
            lo = np.array([get(S, m, me, e, "p_large12_lo") for e in etas])
            hi = np.array([get(S, m, me, e, "p_large12_hi") for e in etas])
            xx = xs + (k - (len(ms) - 1) / 2) * 0.11
            c = col.get(m, col["M1"])
            kw = dict(ls="--", mfc="white") if m == "M1r" else {}
            ax.errorbar(xx, p, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], color=c, marker=mark[m], ms=3.5, lw=1.3, capsize=1.5, elinewidth=0.7,
                        label=names[m], **kw)
        ax.set_xticks(xs, [str(e) for e in etas])
        ax.set_ylim(-0.04, 1.0)
        ax.set_xlim(-0.4, len(etas) - 0.6)
        ax.set_xlabel("Usable share of bandwidth")
        ax.set_title(title)
    axs[0].set_ylabel("Share of runs with a large outbreak")
    ax = axs[2]
    for m in ("M0", "M1", "M2"):
        for me, ls in ((0.0, "-"), (1.0, ":")):
            r = np.array([get(A, m, me, e, "R_star") for e in etas])
            ax.semilogy(xs, r, color=col[m], ls=ls, marker=mark[m], ms=3.5, lw=1.3)
    ax.axhline(1, color=GREY, lw=0.8, ls="--")
    ax.set_xticks(xs, [str(e) for e in etas])
    ax.set_xlim(-0.4, len(etas) - 0.6)
    ax.set_yticks([0.1, 1, 10], ["0.1", "1", "10"])
    ax.set_xlabel("Usable share of bandwidth")
    ax.set_ylabel(r"Reproduction number $R_*$")
    ax.set_title("Network-level threshold")
    ax.text(0.03, 0.04, "solid: no interruption\ndotted: baseline rates", transform=ax.transAxes, fontsize=7, color="k", va="bottom")
    for ax, s in zip(axs, "abc"):
        letter(ax, s, dx=-0.3)
    h, lab = axs[1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.17), handlelength=2.0, columnspacing=1.4)
    fig.subplots_adjust(wspace=0.55)
    fig.savefig(path)
    return fig


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "sim_out_v03"
    figdir = sys.argv[2] if len(sys.argv) > 2 else "fig"
    tag = sys.argv[3] if len(sys.argv) > 3 else "v03"          # v0.4: python3 figures_v03.py sim_out_v04 fig v04
    os.makedirs(figdir, exist_ok=True)
    if tag == "v03":
        fig_growth(os.path.join(figdir, "fig_growth_rate_v03.png"))
    if os.path.exists(os.path.join(out, "analytic_mech_bandwidth.csv")):
        fig_bandwidth(out, os.path.join(figdir, f"fig_bandwidth_{tag}.png"))
