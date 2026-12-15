#!/usr/bin/env python3
"""
make_tables_v03.py -- numbers and tables of manuscript v0.3, generated from the csv files.

Usage: python3 make_tables_v03.py <sim_out (v0.2)> <sim_out_v03> <gen folder> [model folder]
Writes numbers_v03.tex, mech_thresholds.tex, mech_table.tex, sens_table.tex, bw_table.tex,
grid_m1_table.tex and checks_v03.csv into the gen folder.
"""
import csv
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import netcontam as nc  # noqa: E402
import netcontam2 as n2  # noqa: E402

OLD, NEW, GEN = sys.argv[1], sys.argv[2], sys.argv[3]
MODEL = sys.argv[4] if len(sys.argv) > 4 else os.path.normpath(os.path.join(HERE, "..", "..", "model"))
os.makedirs(GEN, exist_ok=True)
M = {}                                   # macro name -> text


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fl(d, k):
    v = d.get(k, "")
    return float(v) if v not in ("", "nan", "inf") else (float("inf") if v == "inf" else float("nan"))


def f2(x):
    return "--" if not np.isfinite(x) else f"{x:.2f}"


def f1(x):
    return "--" if not np.isfinite(x) else f"{x:.1f}"


def sel(rows, **kw):
    out = []
    for d in rows:
        if all((d[k] == v) if isinstance(v, str) else abs(float(d[k]) - v) < 1e-9 for k, v in kw.items()):
            out.append(d)
    return out


def one(rows, **kw):
    r = sel(rows, **kw)
    assert len(r) == 1, (kw, len(r))
    return r[0]


# ---------------------------------------------------------------- baseline under four mechanics
mech = read(os.path.join(NEW, "mech_summary.csv"))
ana = read(os.path.join(NEW, "analytic_mech_bandwidth.csv"))
NAMES = {"M0": "M0: self-contained, parallel", "M1": "M1: source-dependent, parallel",
         "M2": "M2: source-dependent, serial", "M3": "M3: source-dependent, serial, shared links"}
with open(os.path.join(GEN, "mech_thresholds.tex"), "w") as f:
    for m in ("M0", "M1", "M2", "M3"):
        a = one(ana, mech=m, m_delta=1.0, m_eps=1.0, eta=0.2)
        if m == "M3":
            f.write(f"{NAMES[m]} & -- & {f1(fl(a, 'R_net_bound'))} & -- & --\\\\\n")
        else:
            f.write(f"{NAMES[m]} & {f1(fl(a, 'R0_host'))} & {f1(fl(a, 'R_net_bound'))} & {f1(fl(a, 'R_star'))} "
                    f"({f1(fl(a, 'R_star_lo'))}--{f1(fl(a, 'R_star_hi'))}) & {fl(a, 'p_contained_origin'):.3f}\\\\\n")
        tag = {"M0": "Mz", "M1": "Mo", "M2": "Mt", "M3": "Mh"}[m]
        M[f"Vthr{tag}Rstar"] = f1(fl(a, "R_star"))
        M[f"Vthr{tag}Lo"], M[f"Vthr{tag}Hi"] = f1(fl(a, "R_star_lo")), f1(fl(a, "R_star_hi"))
    f.write("\\bottomrule\n")
with open(os.path.join(GEN, "mech_table.tex"), "w") as f:
    for m in ("M0", "M1", "M2", "M3"):
        d = one(mech, mech=m)
        f.write(f"{m} & {f2(fl(d, 'p_escape'))} & {f2(fl(d, 'p_large12'))} ({f2(fl(d, 'p_large12_lo'))}--{f2(fl(d, 'p_large12_hi'))}) & "
                f"{f1(fl(d, 'median_day_of_peak_large'))} & {fl(d, 'median_hosts'):.0f} & {100 * fl(d, 'share_interrupted'):.1f} & "
                f"{100 * fl(d, 'share_aborted'):.1f}\\\\\n")
    f.write("\\bottomrule\n")
pl = [fl(one(mech, mech=m), "p_large12") for m in ("M0", "M1", "M2", "M3")]
pk = [fl(one(mech, mech=m), "median_day_of_peak_large") for m in ("M0", "M1", "M2", "M3")]
M["VmechPlargeMin"], M["VmechPlargeMax"] = f2(min(pl)), f2(max(pl))
M["VmechPeakMin"], M["VmechPeakMax"] = f1(min(pk)), f1(max(pk))
M["VmechAbort"] = f"{100 * fl(one(mech, mech='M1'), 'share_aborted'):.1f}"

# ---------------------------------------------------------------- bandwidth
bw = read(os.path.join(NEW, "bandwidth_summary.csv"))
TM = {"M0": "Mz", "M1": "Mo", "M2": "Mt", "M3": "Mh", "M1r": "Mor", "M3r": "Mhr"}
TE = {0.0: "Ez", 1.0: "Eo", 8.0: "Ee"}
TA = {0.2: "A", 0.05: "B", 0.02: "C", 0.01: "D"}
with open(os.path.join(GEN, "bw_table.tex"), "w") as f:
    for d in bw:
        m, me, eta = d["mech"], float(d["m_eps"]), float(d["eta"])
        a = one(ana, mech=m, m_delta=3.0, m_eps=me, eta=eta)
        key = f"Vbw{TM[m]}{TE[me]}{TA[eta]}"
        M[key + "P"] = f2(fl(d, "p_large12"))
        M[key + "Peak"] = f1(fl(d, "median_day_of_peak_large"))
        M[key + "R"] = f2(fl(a, "R_star"))
        r0 = fl(a, "R0_host")
        f.write(f"{m} & {me:g} & {eta:g} & {f2(r0)} & {f2(fl(a, 'R_net_bound'))} & {f2(fl(a, 'R_star'))} & {f2(fl(d, 'p_escape'))} & "
                f"{f2(fl(d, 'p_large12'))} ({f2(fl(d, 'p_large12_lo'))}--{f2(fl(d, 'p_large12_hi'))}) & {f1(fl(d, 'mean_nets'))} & "
                f"{f1(fl(d, 'median_day_of_peak_large'))}\\\\\n")
for tag, m in (("Mz", "M0"),):
    p = [fl(one(bw, mech=m, m_eps=0.0, eta=e), "p_large12") for e in TA]
    r = [fl(one(ana, mech=m, m_delta=3.0, m_eps=0.0, eta=e), "R_star") for e in TA]
    M["VbwMzEzMin"], M["VbwMzEzMax"] = f2(min(p)), f2(max(p))
    M["VbwMzEzRmin"], M["VbwMzEzRmax"] = f2(min(r)), f2(max(r))
sc = n2.build2(MODEL, m_delta=3.0, eta=0.01)
o = sc["o"]
cl = int(np.where(sc["env"] == "cloud")[0][0])
M["VbwTauUni"] = f1(float(sc["tau_rem"][o, cl]))
M["VbwLifeUni"] = f"{1 / sc['delta'][o]:.0f}"

# ---------------------------------------------------------------- sensitivity
sens = read(os.path.join(NEW, "sens_summary.csv"))
asens = read(os.path.join(NEW, "analytic_sens.csv"))
labels = []
for d in sens:
    if d["label"] not in labels:
        labels.append(d["label"])
with open(os.path.join(GEN, "sens_table.tex"), "w") as f:
    for lab in labels:
        rs, ps = [], []
        for md in (1.0, 4.0, 8.0):
            a = one(asens, label=lab, m_delta=md)
            d = one(sens, label=lab, m_delta=md)
            rs.append(f2(fl(a, "R_star")))
            ps.append(f"{f2(fl(d, 'p_large12'))} ({f2(fl(d, 'p_large12_lo'))}--{f2(fl(d, 'p_large12_hi'))})")
        name = lab[0].upper() + lab[1:]
        name = name.replace("L = ", "$L=$ ").replace("90 d", "90 days")
        f.write(f"{name} & " + " & ".join(rs) + " & " + " & ".join(ps) + "\\\\\n")
    f.write("\\bottomrule\n")

# ---------------------------------------------------------------- threshold map of v0.2: intervals and tests
runs = read(os.path.join(OLD, "grid_runs.csv"))
an0 = read(os.path.join(OLD, "analytic.csv"))
cells = sorted({(float(d["m_delta"]), float(d["m_eps"])) for d in runs})
chk = []
zq = 1.959964
for md, me in cells:
    rr = [d for d in runs if float(d["m_delta"]) == md and float(d["m_eps"]) == me]
    nets = np.array([float(d["nets_ever"]) for d in rr])
    a = sel(an0, m_delta=md, m_eps=me, eta=0.2)[0]      # the file lists (3, 1, 0.2) twice, with equal values
    scn = n2.build2(MODEL, m_delta=md, m_eps=me)
    S = n2.pair_success(scn, n2.MECH["M0"])
    Bm = np.array([fl(a, "B_" + e) for e in scn["env"]])
    Ms = Bm[:, None] * S
    rs = nc.spectral_radius(Ms)
    pred = float(np.linalg.solve(np.eye(len(Ms)) - Ms, np.ones(len(Ms)))[scn["o"]]) if rs < 1 else float("inf")
    n = len(nets)
    se = nets.std(ddof=1) / math.sqrt(n)
    row = dict(m_delta=md, m_eps=me, runs=n, R_star=fl(a, "R_star_mc"), R_star_check=rs, R_net_bound=fl(a, "R_net_bound"),
               mean_nets=nets.mean(), se_nets=se, bound_nets=fl(a, "expected_nets_bound"), branching_nets=pred)
    for thr in (6, 12, 24):
        k = int((nets >= thr).sum())
        row[f"p_large{thr}"] = k / n
        lo, hi = n2.wilson(k, n)
        row[f"p_large{thr}_lo"], row[f"p_large{thr}_hi"] = lo, hi
    row["z_bound"] = (nets.mean() - row["bound_nets"]) / se if np.isfinite(row["bound_nets"]) and se > 0 else float("nan")
    row["z_branching"] = (nets.mean() - pred) / se if np.isfinite(pred) and se > 0 else float("nan")
    chk.append(row)
n2.write_csv(os.path.join(GEN, "checks_v03.csv"), chk)
sup = [c for c in chk if c["R_star"] > 1]
sub = [c for c in chk if c["R_star"] < 1]
for thr, nm in ((6, "Six"), (12, "Twelve"), (24, "Twentyfour")):
    M[f"Vdef{nm}SupMin"] = f2(min(c[f"p_large{thr}"] for c in sup))
    M[f"Vdef{nm}SubMax"] = f2(max(c[f"p_large{thr}"] for c in sub))
M["VgridCIhalf"] = f2(max((c["p_large12_hi"] - c["p_large12_lo"]) / 2 for c in chk))
bd = [c for c in chk if c["R_net_bound"] < 1]
zb = np.array([c["z_bound"] for c in bd])
zb = zb[np.isfinite(zb)]
M["VboundN"] = str(len(bd))
M["VboundNabove"] = str(int((zb > 0).sum()))
M["VboundMaxZ"] = f1(zb.max())
M["VboundNsig"] = str(int((zb > 1.645).sum()))
br = [c for c in sub if np.isfinite(c["z_branching"])]
ratio = np.array([c["mean_nets"] / c["branching_nets"] for c in br])
zz = np.array([c["z_branching"] for c in br])
M["VbrN"] = str(len(br))
M["VbrNabove"] = str(int((zz > 0).sum()))
M["VbrNsig"] = str(int((zz > 1.645).sum()))
M["VbrRatioMin"], M["VbrRatioMax"] = f2(ratio.min()), f2(ratio.max())
M["VbrMaxZ"] = f1(zz.max())
near = [c for c in br if c["R_star"] > 0.5]
M["VbrNearN"] = str(len(near))
M["VbrNearRatioMin"] = f2(min(c["mean_nets"] / c["branching_nets"] for c in near))
M["VbrNearRatioMax"] = f2(max(c["mean_nets"] / c["branching_nets"] for c in near))
M["VbrCheckMaxDiff"] = f2(max(abs(c["R_star"] - c["R_star_check"]) for c in chk))
far = [c for c in br if c["R_star"] < 0.3]
M["VbrFarN"] = str(len(far))
M["VbrFarExcess"] = f2(float(np.mean([c["mean_nets"] - c["branching_nets"] for c in far])))
val = read(os.path.join(OLD, "validation", "grid_runs.csv"))
for md, nm in ((8.0, "Eight"), (16.0, "Sixteen")):
    x = np.array([float(d["nets_ever"]) for d in val if float(d["m_delta"]) == md and float(d["m_eps"]) == 1.0])
    c = [c for c in chk if c["m_delta"] == md and c["m_eps"] == 1.0][0]
    M[f"Vval{nm}Nets"], M[f"Vval{nm}SE"] = f2(x.mean()), f2(x.std(ddof=1) / math.sqrt(len(x)))
    M[f"Vval{nm}Pred"] = f2(c["branching_nets"])

# ---------------------------------------------------------------- threshold map with source-dependent transfers
gp = os.path.join(NEW, "grid_summary.csv")
if os.path.exists(gp) and os.path.exists(os.path.join(NEW, "analytic_grid.csv")):
    g = read(gp)
    ag = read(os.path.join(NEW, "analytic_grid.csv"))
    rows = []
    with open(os.path.join(GEN, "grid_m1_table.tex"), "w") as f:
        for d in g:
            a = one(ag, m_delta=float(d["m_delta"]), m_eps=float(d["m_eps"]))
            rows.append((fl(a, "R_star"), fl(d, "p_large12"), fl(a, "R0_host"), fl(a, "R_net_bound")))
            f.write(f"{float(d['m_delta']):g} & {float(d['m_eps']):g} & {f2(fl(a, 'R0_host'))} & {f2(fl(a, 'R_net_bound'))} & {f2(fl(a, 'R_star'))} & "
                    f"{f2(fl(d, 'p_escape'))} & {f2(fl(d, 'p_large12'))} & {f1(fl(d, 'mean_nets'))} & {fl(d, 'mean_hosts'):.0f}\\\\\n")
    rows = np.array(rows)
    s1, s0 = rows[rows[:, 0] > 1], rows[rows[:, 0] < 1]
    M["VgoNsup"], M["VgoNsub"] = str(len(s1)), str(len(s0))
    M["VgoSupMin"], M["VgoSupMax"] = f2(s1[:, 1].min()), f2(s1[:, 1].max())
    M["VgoSubMax"] = f2(s0[:, 1].max())
    M["VgoSubZero"] = str(int((s0[:, 1] == 0).sum()))
    M["VgoSubMaxR"] = f2(s0[np.argmax(s0[:, 1]), 0])
    h1 = rows[rows[:, 2] > 1]
    M["VgoNhostSup"] = str(len(h1))
    M["VgoNhostSupNoOutbreak"] = str(int((h1[:, 1] == 0).sum()))

with open(os.path.join(GEN, "numbers_v03.tex"), "w") as f:
    f.write("% generated by sim/make_tables_v03.py from sim_out/*.csv and sim_out_v03/*.csv; do not edit by hand\n")
    for k in sorted(M):
        f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
print(len(M), "macros written")
for k in sorted(M):
    if not k.startswith("Vbw") or k in ("VbwTauUni", "VbwLifeUni", "VbwMzEzMin", "VbwMzEzMax", "VbwMzEzRmin", "VbwMzEzRmax"):
        print(f"  {k} = {M[k]}")
