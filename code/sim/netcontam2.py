#!/usr/bin/env python3
"""
netcontam2.py -- transfer mechanics for the network contamination simulation (manuscript v0.3).

netcontam.py (v0.2) is left unchanged, so that the v0.2 results regenerate. This file adds an engine in
which every transfer is tracked with its source host and its progress, and four options:

  src_dep   source-dependent transfers: a transfer is aborted when its source host is remediated;
  serial    serial sources: a contaminated host sends one copy at a time and makes attempts only
            while it is not sending;
  share     shared links: the usable uplink rate of a network is divided equally among the transfers
            between networks that leave it or enter it at the same time;
  nu        resumable transfers: an interrupted transfer pauses, keeps its progress and resumes at
            rate nu (per hour); None means that an interrupted transfer is lost.

Mechanics used in the manuscript:
  M0  self-contained transfers, parallel sources (the mechanics of v0.2)
  M1  source-dependent transfers, parallel sources
  M2  source-dependent transfers, serial sources
  M3  source-dependent transfers, serial sources, shared links
  M1r, M3r  M1 and M3 with resumable transfers (nu = 0.25 per hour)

Commands (see `python3 netcontam2.py -h`): mech, bandwidth, sens, grid, gridind, analytic.
Added for manuscript v0.4 without change of the defaults, so that the v0.3 commands regenerate the v0.3
results: the experiment gridind (the 48 cells of the threshold map with independent seeds, mechanics M0)
and the options --n-ser and --n-boot of analytic.
Needs Python 3.9+ and NumPy only. All parameter values are illustrative choices, not measurements.
"""
import argparse
import csv
import heapq
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import netcontam as nc  # noqa: E402

MECH = {
    "M0": dict(src_dep=False, serial=False, share=False, nu=None),
    "M1": dict(src_dep=True, serial=False, share=False, nu=None),
    "M2": dict(src_dep=True, serial=True, share=False, nu=None),
    "M3": dict(src_dep=True, serial=True, share=True, nu=None),
    "M1r": dict(src_dep=True, serial=False, share=False, nu=0.25),
    "M3r": dict(src_dep=True, serial=True, share=True, nu=0.25),
}
ENVS = nc.ENVS


# ----------------------------------------------------------------------------------------------
# scenario
# ----------------------------------------------------------------------------------------------
def resolve_origin(model_dir, name):
    """Named origins for the sensitivity runs; any other name is taken as a network id."""
    sc = nc.build(model_dir)
    _, D = nc._GRAPH_CACHE[model_dir]
    o, env, ids = sc["o"], sc["env"], sc["ids"]
    if name == "nearest_cloud":
        cand = np.where(env == "cloud")[0]
        return ids[int(cand[np.argmin(D[o, cand])])]
    if name == "nearest_enterprise":
        cand = np.where(env == "enterprise")[0]
        return ids[int(cand[np.argmin(D[o, cand])])]
    if name == "remote_university":
        cand = np.where(env == "university")[0]
        cl = np.where(env == "cloud")[0]
        return ids[int(cand[np.argmax(D[np.ix_(cand, cl)].mean(1))])]
    return name


def build2(model_dir, m_delta=1.0, m_eps=1.0, eta=None, horizon_h=None, over=None):
    """Scenario arrays of netcontam.build plus link rates; `over` overrides entries of DEFAULT_PAR
    (dt_h, origin, L_hops) and may set k_exp, the exponent of the network size in the target weights."""
    par = dict(nc.DEFAULT_PAR)
    over = dict(over or {})
    if "origin" in over:
        over["origin"] = resolve_origin(model_dir, over["origin"])
    par.update(over)
    sc = nc.build(model_dir, par=par, m_delta=m_delta, m_eps=m_eps, eta=eta, horizon_h=horizon_h)
    _, D = nc._GRAPH_CACHE[model_dir]
    par = sc["par"]
    sc["up"] = np.array([par["uplink"][e] for e in sc["env"]])
    sc["lan"] = np.array([par["lan"][e] for e in sc["env"]])
    kx = par.get("k_exp", 1.0)
    if kx != 1.0:
        W = (sc["K"][None, :] ** kx) * np.exp(-(D - 1) / par["L_hops"])
        np.fill_diagonal(W, 0)
        W /= W.sum(1, keepdims=True)
        sc["W"], sc["cumW"] = W, np.cumsum(W, 1)
    return sc


# ----------------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------------
def run2(sc, seed, mech, keep_tot=False):
    """One run. Order within a time step: (a) transfers completed in the previous step become
    contaminated hosts; (b) attempts; (c) progress, interruption and resumption of transfers;
    (d) detection and remediation of hosts, and abort of the transfers of remediated sources."""
    par = sc["par"]
    src_dep, serial, share, nu = mech["src_dep"], mech["serial"], mech["share"], mech["nu"]
    K, env, o = sc["K"], sc["env"], sc["o"]
    nE, nH = len(K), int(K.sum())
    dt = par["dt_h"]
    T = int(round(par["horizon_h"] / dt))
    lam, p_local, p_loc_succ = par["lam"], par["p_local"], par["p_succ"]["local"]
    psucc, eps_src, eps_loc, cumW = sc["psucc"], sc["eps_src"], sc["eps_loc"], sc["cumW"]
    bits, setup = par["size_bits"], par["setup_h"]
    up_h = sc["up"] * sc["eta"] * 3600.0          # usable bits per hour at the edge of a network
    lan_h = sc["lan"] * sc["eta"] * 3600.0
    pdet = 1 - np.exp(-sc["delta"] * dt)
    p_res = 1 - math.exp(-nu * dt) if nu else 0.0
    tol_b = bits * 1e-12
    r = np.random.default_rng(seed)

    C = np.zeros(nE, int)
    Rm = np.zeros(nE, int)
    free = K.copy()
    C[o] = 1
    free[o] -= 1
    H = [[] for _ in range(nE)]                   # contaminated hosts of each network
    Idle = [[] for _ in range(nE)]                # those not sending (serial sources)
    H[o].append(0)
    Idle[o].append(0)
    out = {0: set()}                              # host -> slots of its transfers in progress
    nid = 1
    t_on = np.zeros(nH, bool)
    t_run = np.zeros(nH, bool)
    t_pause = np.zeros(nH, bool)
    t_loc = np.zeros(nH, bool)
    t_src = np.zeros(nH, int)
    t_dst = np.zeros(nH, int)
    t_host = np.zeros(nH, np.int64)
    t_wb = np.zeros(nH)                           # bits still to send
    t_ws = np.zeros(nH)                           # set-up time still to spend, hours
    t_eps = np.zeros(nH)
    t_rate = np.zeros(nH)                         # bits per hour when the link is not shared
    slots = list(range(nH - 1, -1, -1))
    done = []
    n_active = 0
    first = np.full(nE, np.inf)
    first[o] = 0.0
    n_start = n_int = n_abort = 0
    peak, s_peak = 1, 0
    tot = np.zeros(T + 1, int)
    tot[0] = 1

    for s in range(T):
        t = s * dt
        # (a) completed transfers
        if done:
            for k in done:
                if not t_on[k]:
                    continue                       # aborted after completion, in step (d)
                j, h = int(t_dst[k]), int(t_host[k])
                t_on[k] = False
                slots.append(k)
                n_active -= 1
                oh = out.get(h)
                if oh is not None:
                    oh.discard(k)
                    if serial:
                        Idle[int(t_src[k])].append(h)
                C[j] += 1
                H[j].append(nid)
                Idle[j].append(nid)
                out[nid] = set()
                nid += 1
                if first[j] == np.inf:
                    first[j] = t
            done = []
        # (b) attempts
        act = np.nonzero(C)[0]
        if act.size:
            n_att = np.array([len(Idle[i]) for i in act]) if serial else C[act]
            nas = r.poisson(lam * n_att * dt)
            for i, na in zip(act[nas > 0].tolist(), nas[nas > 0].tolist()):
                idle = Idle[i]
                for _ in range(na):
                    if serial:
                        if not idle:
                            break
                        kk = int(r.integers(len(idle)))
                    if free[i] > 0 and r.random() < p_local:
                        j, p, e, loc = i, p_loc_succ, eps_loc, True
                    else:
                        j = int(np.searchsorted(cumW[i], r.random() * cumW[i, -1]))
                        p, e, loc = psucc[j], eps_src[i], False
                    if free[j] > 0 and r.random() < p:
                        if serial:
                            h = idle[kk]
                            idle[kk] = idle[-1]
                            idle.pop()
                        else:
                            h = H[i][int(r.integers(len(H[i])))]
                        k = slots.pop()
                        t_on[k] = t_run[k] = True
                        t_pause[k] = False
                        t_loc[k] = loc
                        t_src[k], t_dst[k], t_host[k] = i, j, h
                        t_wb[k], t_ws[k], t_eps[k] = bits, setup, e
                        t_rate[k] = lan_h[i] if loc else min(up_h[i], up_h[j])
                        out[h].add(k)
                        free[j] -= 1
                        n_start += 1
                        n_active += 1
        # (c) transfers in progress
        if n_active:
            pau = np.flatnonzero(t_pause) if nu else None
            ri = np.flatnonzero(t_run)
            if ri.size:
                rate = t_rate[ri]
                if share:
                    rm = ~t_loc[ri]
                    if rm.any():
                        si, di = t_src[ri[rm]], t_dst[ri[rm]]
                        n_out = np.bincount(si, minlength=nE)
                        n_in = np.bincount(di, minlength=nE)
                        rate[rm] = np.minimum(up_h[si] / n_out[si], up_h[di] / n_in[di])
                wb, ws = t_wb[ri], t_ws[ri]
                t1 = np.minimum(dt, wb / rate)
                t2 = np.minimum(dt - t1, ws)
                hit = r.random(ri.size) < -np.expm1(-t_eps[ri] * (t1 + t2))
                ok = ~hit
                wb = wb - rate * t1
                ws = ws - t2
                t_wb[ri[ok]] = wb[ok]
                t_ws[ri[ok]] = ws[ok]
                fin = ri[ok & (wb <= tol_b) & (ws <= 1e-9)]
                if fin.size:
                    t_run[fin] = False
                    done = fin.tolist()
                if hit.any():
                    hk = ri[hit]
                    n_int += hk.size
                    if nu:
                        t_run[hk] = False
                        t_pause[hk] = True
                    else:
                        for k in hk.tolist():
                            t_on[k] = t_run[k] = False
                            slots.append(k)
                            n_active -= 1
                            free[t_dst[k]] += 1
                            h = int(t_host[k])
                            oh = out.get(h)
                            if oh is not None:
                                oh.discard(k)
                                if serial:
                                    Idle[int(t_src[k])].append(h)
            if nu and pau.size:
                back = pau[r.random(pau.size) < p_res]
                t_pause[back] = False
                t_run[back] = True
        # (d) detection and remediation
        if act.size:
            rem = r.binomial(C[act], pdet[act])
            for i, m in zip(act[rem > 0].tolist(), rem[rem > 0].tolist()):
                Hi = H[i]
                for _ in range(m):
                    kk = int(r.integers(len(Hi)))
                    h = Hi[kk]
                    Hi[kk] = Hi[-1]
                    Hi.pop()
                    toks = out.pop(h)
                    if h in Idle[i]:
                        Idle[i].remove(h)
                    if src_dep:
                        for k in toks:
                            t_on[k] = t_run[k] = t_pause[k] = False
                            slots.append(k)
                            n_active -= 1
                            free[t_dst[k]] += 1
                            n_abort += 1
                C[i] -= m
                Rm[i] += m
        tot[s + 1] = C.sum()
        if tot[s + 1] > peak:
            peak, s_peak = int(tot[s + 1]), s + 1
        if tot[s + 1] == 0 and n_active == 0:
            break
    other = np.arange(nE) != o
    ev = np.isfinite(first)
    t_esc = first[other].min()
    cloud = env == "cloud"
    res = dict(seed=seed, escaped=bool(np.isfinite(t_esc)), t_escape=float(t_esc),
               t_first_cloud=float(first[cloud].min()), reached_cloud=bool(ev[cloud].any()),
               other_region=bool(ev[sc["reg"] != sc["reg"][o]].any()),
               peak=int(peak), t_peak=float(s_peak * dt), ever_hosts=int(Rm.sum() + C.sum()),
               nets_ever=int(ev.sum()), n_start=int(n_start), n_int=int(n_int), n_abort=int(n_abort),
               end_C=int(C.sum()), extinct=bool(C.sum() == 0 and n_active == 0))
    if keep_tot:
        res["tot"] = tot
        res["first"] = first
    return res


def isolated2(sc, i, seed, src_dep=False, serial=False, horizon_h=20000.0):
    """Network i seeded with one contaminated host in a world in which every other network stays
    susceptible: transfers to other networks run (and occupy a serial source) but their copies are
    only counted. Returns the number of attempts aimed at other networks, the number of hosts of the
    network ever contaminated, the contaminated host-hours, and the completed copies per network."""
    par = sc["par"]
    dt = par["dt_h"]
    lam, p_local, p_loc_succ = par["lam"], par["p_local"], par["p_succ"]["local"]
    Ki, tau_l, e_l = int(sc["K"][i]), float(sc["tau_loc"][i]), float(sc["eps_loc"])
    e_r, tau_r, cw, psucc = float(sc["eps_src"][i]), sc["tau_rem"][i], sc["cumW"][i], sc["psucc"]
    pdet = 1 - math.exp(-sc["delta"][i] * dt)
    r = np.random.default_rng(seed)
    hosts, idle, out = [0], [0], {0: set()}
    nid, free, ever, B, hh, seq = 1, Ki - 1, 1, 0, 0.0, 0
    copies = np.zeros(len(sc["K"]), int)
    pend, dead, is_loc = [], set(), {}
    for s in range(int(horizon_h / dt)):
        t = s * dt
        while pend and pend[0][0] <= t + 1e-12:
            _, q, kind, src, j = heapq.heappop(pend)
            loc = is_loc.pop(q)
            if q in dead:
                dead.discard(q)
                continue
            oh = out.get(src)
            if oh is not None:
                oh.discard(q)
                if serial:
                    idle.append(src)
            if kind == 1:
                if loc:
                    hosts.append(nid)
                    idle.append(nid)
                    out[nid] = set()
                    nid += 1
                    ever += 1
                else:
                    copies[j] += 1
            elif loc:
                free += 1
        if hosts:
            na = r.poisson(lam * (len(idle) if serial else len(hosts)) * dt)
            for _ in range(na):
                if serial:
                    if not idle:
                        break
                    kk = int(r.integers(len(idle)))
                    src = idle[kk]
                else:
                    src = hosts[int(r.integers(len(hosts)))]
                started = False
                if free > 0 and r.random() < p_local:
                    if r.random() < p_loc_succ:
                        free -= 1
                        ti = r.exponential(1 / e_l) if e_l > 0 else math.inf
                        ev = (t + ti, seq, 0, src, -1) if ti < tau_l else (t + tau_l, seq, 1, src, -1)
                        is_loc[seq] = True
                        started = True
                else:
                    B += 1
                    j = int(np.searchsorted(cw, r.random() * cw[-1]))
                    if r.random() < psucc[j]:
                        ti = r.exponential(1 / e_r) if e_r > 0 else math.inf
                        ev = (t + ti, seq, 0, src, j) if ti < tau_r[j] else (t + tau_r[j], seq, 1, src, j)
                        is_loc[seq] = False
                        started = True
                if started:
                    heapq.heappush(pend, ev)
                    out[src].add(seq)
                    seq += 1
                    if serial:
                        idle[kk] = idle[-1]
                        idle.pop()
            hh += len(hosts) * dt
            for _ in range(r.binomial(len(hosts), pdet)):
                kk = int(r.integers(len(hosts)))
                h = hosts[kk]
                hosts[kk] = hosts[-1]
                hosts.pop()
                toks = out.pop(h)
                if h in idle:
                    idle.remove(h)
                if src_dep:
                    for q in toks:
                        dead.add(q)
                        if is_loc[q]:
                            free += 1
        if not hosts and (src_dep or not pend):
            break
    return B, ever, hh, copies


# ----------------------------------------------------------------------------------------------
# threshold quantities
# ----------------------------------------------------------------------------------------------
def survival(sc, mech):
    """Probability that the source is still contaminated when its transfer ends, as the engine
    resolves it (the source has to pass one detection test in each time step of the transfer)."""
    if not mech["src_dep"]:
        return 1.0, 1.0
    dt = sc["par"]["dt_h"]
    n_rem = np.ceil(sc["tau_rem"] / dt - 1e-9)
    n_loc = np.ceil(sc["tau_loc"] / dt - 1e-9)
    return np.exp(-sc["delta"][:, None] * dt * n_rem), np.exp(-sc["delta"] * dt * n_loc)


def host_ngm2(sc, mech):
    """Host-level next-generation matrix. Parallel sources: engine-exact first-order rates. Serial
    sources: the closed form of the continuous-time model. Shared links: no closed form (None)."""
    par = sc["par"]
    if mech["share"]:
        return None
    lam, pl = par["lam"], par["p_local"]
    a_rem = lam * (1 - pl) * sc["W"] * sc["psucc"][None, :]
    a_loc = lam * pl * par["p_succ"]["local"]
    d, e, el = sc["delta"], sc["eps_src"], sc["eps_loc"]
    if not mech["serial"]:
        if mech["nu"]:
            nu = mech["nu"]
            q_rem = np.exp(-d[:, None] * sc["tau_rem"] * (1 + e[:, None] / (nu + d[:, None])))
            q_loc = np.exp(-d * sc["tau_loc"] * (1 + el / (nu + d)))
            life = 1 / d
        else:
            q_rem, q_loc = nc.completion(sc)
            s_rem, s_loc = survival(sc, mech)
            q_rem, q_loc = q_rem * s_rem, q_loc * s_loc
            life = nc.mean_life(sc)
        M = a_rem * q_rem * life[:, None]
        M[np.diag_indices_from(M)] = a_loc * q_loc * life
        return M
    c = np.exp(-(e + d)[:, None] * sc["tau_rem"])
    b = (e / (e + d))[:, None] * (1 - c)
    cl = np.exp(-(el + d) * sc["tau_loc"])
    bl = el / (el + d) * (1 - cl)
    beta = a_rem.sum(1) + a_loc
    a = beta / (beta + d)
    back = ((a_rem * (c + b)).sum(1) + a_loc * (cl + bl)) / beta      # probability of returning to idle
    M = (a / beta / (1 - a * back))[:, None] * a_rem * c
    M[np.diag_indices_from(M)] = a / beta / (1 - a * back) * a_loc * cl
    return M


def pair_success(sc, mech):
    """Probability that an attempt of network i aimed outside goes to j, succeeds and completes."""
    if mech["nu"]:                                   # resumable: continuous-time closed form
        d, e = sc["delta"][:, None], sc["eps_src"][:, None]
        q = np.exp(-d * sc["tau_rem"] * (1 + e / (mech["nu"] + d))) if mech["src_dep"] else 1.0
        return sc["W"] * sc["psucc"][None, :] * q
    q_rem, _ = nc.completion(sc)
    s_rem, _ = survival(sc, mech)
    return sc["W"] * sc["psucc"][None, :] * q_rem * s_rem


def net_bound2(sc, mech):
    return sc["K"][:, None] * sc["par"]["lam"] * pair_success(sc, mech) * nc.mean_life(sc)[:, None]


def net_mc2(sc, mech, n_iso=1000, n_ser=200, seed0=500000, n_boot=300):
    """Network-level reproduction number R* = rho(E[B_i] * pair success), with B_i the number of attempts
    aimed at other networks during an outbreak in network i that receives no further copies. Every such
    attempt selects its target, succeeds and completes independently of the past, so the product is exact
    for all mechanics without shared links. For parallel sources B_i depends only on the type of network
    (one ensemble of n_iso runs per type; the origin stands for its own type). For serial sources it
    depends on the network, because a source is occupied for the copy time of the target it selected
    (n_ser runs for every network, n_iso for the origin). Also returns a bootstrap interval and the
    share of origin ensembles from which no completed copy left the network."""
    env, o, nE = sc["env"], sc["o"], len(sc["K"])
    S = pair_success(sc, mech)
    sd, se = mech["src_dep"], mech["serial"]
    if se:
        owner = np.arange(nE)
        reps = [(i, n_iso if i == o else n_ser) for i in range(nE)]
    else:
        owner = np.array([ENVS.index(e) for e in env])
        reps = [(o if env[o] == e else int(np.where(env == e)[0][0]), n_iso) for e in ENVS]
    Bs, ever, p_cont = [], [], float("nan")
    for k, (i, n) in enumerate(reps):
        res = [isolated2(sc, i, seed0 + 100000 * k + m, sd, se) for m in range(n)]
        Bs.append(np.array([x[0] for x in res], float))
        ever.append(float(np.mean([x[1] for x in res])))
        if i == o:
            p_cont = float(np.mean([x[3].sum() == 0 for x in res]))

    def rho(bm):
        return nc.spectral_radius(np.asarray(bm)[owner][:, None] * S)
    rb = np.random.default_rng(seed0 + 7)
    boot = [rho([b[rb.integers(len(b), size=len(b))].mean() for b in Bs]) for _ in range(n_boot)]
    lo, hi = (float(x) for x in np.percentile(boot, [2.5, 97.5]))
    bm = np.array([b.mean() for b in Bs])[owner]
    ev = np.array(ever)[owner]
    st = {e: dict(B_mean=float(bm[env == e].mean()), ever_mean=float(ev[env == e].mean())) for e in ENVS}
    return dict(stats=st, p_contained=p_cont, R_fact=rho([b.mean() for b in Bs]), R_lo=lo, R_hi=hi)


# ----------------------------------------------------------------------------------------------
# experiments
# ----------------------------------------------------------------------------------------------
def cond(label, mech="M0", m_delta=1.0, m_eps=1.0, eta=0.2, horizon_h=720.0, **over):
    return dict(label=label, mech=mech, m_delta=float(m_delta), m_eps=float(m_eps), eta=float(eta),
                horizon_h=float(horizon_h), over=tuple(sorted(over.items())))


SENS_VARIANTS = [("reference", {}), ("horizon 90 d", dict(horizon_h=2160.0)), ("step 5 min", dict(dt_h=1 / 12)),
                 ("step 2.5 min", dict(dt_h=1 / 24)), ("origin: cloud", dict(origin="nearest_cloud")),
                 ("origin: enterprise", dict(origin="nearest_enterprise")),
                 ("origin: remote university", dict(origin="remote_university")),
                 ("L = 0.75", dict(L_hops=0.75)), ("L = 3", dict(L_hops=3.0)), ("size exponent 0", dict(k_exp=0.0))]
SENS_CELLS = [1.0, 4.0, 8.0]
BW_ETA = [0.2, 0.05, 0.02, 0.01]
GRID_MD = [1, 2, 3, 4, 6, 8, 12, 16]
GRID_ME = [1, 4, 8, 16, 32, 64]


def experiment(name):
    if name == "mech":
        return [cond(m, mech=m) for m in ("M0", "M1", "M2", "M3")]
    if name == "bandwidth":
        cs = [cond(f"{m}", mech=m, m_delta=3, m_eps=me, eta=eta, horizon_h=2160)
              for m in ("M0", "M1", "M2", "M3") for me in (0, 1, 8) for eta in BW_ETA]
        cs += [cond(f"{m}", mech=m, m_delta=3, m_eps=me, eta=eta, horizon_h=2160)
               for m in ("M1r", "M3r") for me in (1, 8) for eta in BW_ETA]
        return cs
    if name == "sens":
        cs = []
        for lab, ov in SENS_VARIANTS:
            ov = dict(ov)
            hz = ov.pop("horizon_h", 720.0)
            cs += [cond(lab, m_delta=md, horizon_h=hz, **ov) for md in SENS_CELLS]
        return cs
    if name == "grid":
        return [cond("M1", mech="M1", m_delta=md, m_eps=me) for md in GRID_MD for me in GRID_ME]
    if name == "gridind":
        return [cond("M0", mech="M0", m_delta=md, m_eps=me) for md in GRID_MD for me in GRID_ME]
    raise ValueError(name)


def cond_scenario(model_dir, c):
    return build2(model_dir, m_delta=c["m_delta"], m_eps=c["m_eps"], eta=c["eta"], horizon_h=c["horizon_h"],
                  over=dict(c["over"]))


_W = {}


def _job(job):
    model_dir, c, seed = job
    key = tuple(sorted((k, v) for k, v in c.items()))
    if key not in _W:
        _W.clear()
        _W[key] = cond_scenario(model_dir, c)
    res = run2(_W[key], seed, MECH[c["mech"]])
    res["key"] = key
    return res


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


RUN_COLS = ["seed", "escaped", "t_escape", "reached_cloud", "t_first_cloud", "other_region", "peak", "t_peak",
            "ever_hosts", "nets_ever", "n_start", "n_int", "n_abort", "end_C", "extinct"]
COND_COLS = ["label", "mech", "m_delta", "m_eps", "eta", "horizon_h", "over"]


def summarise2(c, rows, nE):
    n = len(rows)
    esc = np.array([d["escaped"] for d in rows])
    nets = np.array([d["nets_ever"] for d in rows], float)
    hosts = np.array([d["ever_hosts"] for d in rows], float)
    big = nets >= 0.1 * nE
    st = sum(d["n_start"] for d in rows)
    g = {k: (c[k] if k != "over" else ";".join(f"{a}={b}" for a, b in c["over"])) for k in COND_COLS}
    g.update(runs=n, p_escape=float(esc.mean()))
    g["p_escape_lo"], g["p_escape_hi"] = wilson(int(esc.sum()), n)
    for thr in (6, 12, 24):
        kk = int((nets >= thr).sum())
        g[f"p_large{thr}"] = kk / n
        g[f"p_large{thr}_lo"], g[f"p_large{thr}_hi"] = wilson(kk, n)
    tp = np.array([d["t_peak"] for d in rows])[big] / 24
    te = np.array([d["t_escape"] for d in rows])[esc]
    g.update(mean_nets=float(nets.mean()), se_nets=float(nets.std(ddof=1) / math.sqrt(n)),
             mean_hosts=float(hosts.mean()), se_hosts=float(hosts.std(ddof=1) / math.sqrt(n)),
             median_nets=float(np.median(nets)), median_hosts=float(np.median(hosts)),
             median_peak_hosts=float(np.median([d["peak"] for d in rows])),
             n_large=int(big.sum()), median_day_of_peak_large=float(np.median(tp)) if big.sum() >= 10 else float("nan"),
             median_h_to_escape=float(np.median(te)) if len(te) else float("nan"),
             share_interrupted=sum(d["n_int"] for d in rows) / st if st else float("nan"),
             share_aborted=sum(d["n_abort"] for d in rows) / st if st else float("nan"),
             share_active_end=float(np.mean([d["end_C"] > 0 for d in rows])))
    return g


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for d in rows:
            w.writerow([d[k] for k in keys])


def cmd_experiment(a):
    conds = experiment(a.cmd)
    jobs, keyof = [], {}
    for n, c in enumerate(conds):
        key = tuple(sorted((k, v) for k, v in c.items()))
        keyof[key] = n
        s0 = a.seed0 + (0 if a.common_seeds else 1000 * n)
        jobs += [(a.model, c, s0 + s) for s in range(a.runs)]
    t0 = time.time()
    res, n = [], len(jobs)
    step = max(1, n // 50)
    print(f"[{a.cmd}] {len(conds)} conditions, {n} runs on {a.workers} worker(s)", flush=True)
    with Pool(a.workers) as pool:
        for k, d in enumerate(pool.imap_unordered(_job, jobs, chunksize=2), 1):
            res.append(d)
            if k % step == 0 or k == n:
                el = time.time() - t0
                print(f"[{a.cmd}] {k}/{n} runs  elapsed {el/60:.1f} min  remaining ~{el/k*(n-k)/60:.1f} min", flush=True)
    res.sort(key=lambda d: (keyof[d["key"]], d["seed"]))
    nE = len(nc.build(a.model)["K"])
    runs, summ = [], []
    for nn, c in enumerate(conds):
        rows = [d for d in res if keyof[d["key"]] == nn]
        g = summarise2(c, rows, nE)
        summ.append(g)
        head = {k: g[k] for k in COND_COLS}
        runs += [dict(**head, **{k: d[k] for k in RUN_COLS}) for d in rows]
    write_csv(os.path.join(a.out, f"{a.cmd}_runs.csv"), runs)
    write_csv(os.path.join(a.out, f"{a.cmd}_summary.csv"), summ)
    print(f"[{a.cmd}] done in {(time.time()-t0)/60:.1f} min", flush=True)


def _analytic(job):
    model_dir, c, n_iso, n_ser, n_boot = job
    sc = cond_scenario(model_dir, c)
    mech = MECH[c["mech"]]
    g = {k: (c[k] if k != "over" else ";".join(f"{a}={b}" for a, b in c["over"])) for k in COND_COLS}
    M = host_ngm2(sc, mech)
    g["R0_host"] = nc.spectral_radius(M) if M is not None else float("nan")
    for e in ENVS:
        i = int(np.where(sc["env"] == e)[0][0])
        g[f"diag_{e}"] = float(M[i, i]) if M is not None else float("nan")
    Mb = net_bound2(sc, mech)
    rb = nc.spectral_radius(Mb)
    g["R_net_bound"] = rb
    g["expected_nets_bound"] = float(np.linalg.solve(np.eye(len(Mb)) - Mb, np.ones(len(Mb)))[sc["o"]]) if rb < 1 else float("inf")
    if mech["share"] or mech["nu"]:
        return g
    mc = net_mc2(sc, mech, n_iso=n_iso, n_ser=n_ser, n_boot=n_boot)
    g.update(R_star=mc["R_fact"], R_star_lo=mc["R_lo"], R_star_hi=mc["R_hi"],
             p_contained_origin=mc["p_contained"], n_iso=n_iso, n_ser=n_ser, n_boot=n_boot)
    for e in ENVS:
        for k in ("B_mean", "ever_mean"):
            g[f"{k}_{e}"] = mc["stats"][e][k]
    return g


def cmd_analytic(a):
    conds = []
    for name in a.sets:
        conds += experiment(name)
    jobs = [(a.model, c, a.n_iso, a.n_ser, a.n_boot) for c in conds]
    t0 = time.time()
    out = []
    print(f"[analytic] {len(jobs)} conditions, {a.n_iso} isolated-network runs per type", flush=True)
    with Pool(a.workers) as pool:
        for k, g in enumerate(pool.imap(_analytic, jobs), 1):
            out.append(g)
            el = time.time() - t0
            print(f"[analytic] {k}/{len(jobs)}  elapsed {el/60:.1f} min  remaining ~{el/k*(len(jobs)-k)/60:.1f} min", flush=True)
    keys = []
    for g in out:
        keys += [k for k in g if k not in keys]
    write_csv(os.path.join(a.out, f"analytic_{'_'.join(a.sets)}.csv"), [{k: g.get(k, "") for k in keys} for g in out])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.normpath(os.path.join(HERE, "..", "..", "model")))
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "sim_out_v03"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, runs, seed0, common in (("mech", 300, 100000, False), ("bandwidth", 60, 200000, False),
                                      ("sens", 120, 400000, False), ("grid", 60, 20000, True),
                                      ("gridind", 300, 900000, False)):
        p = sub.add_parser(name)
        p.add_argument("--runs", type=int, default=runs)
        p.add_argument("--seed0", type=int, default=seed0)
        p.add_argument("--common-seeds", dest="common_seeds", action="store_true", default=common)
    p = sub.add_parser("analytic")
    p.add_argument("sets", nargs="+", choices=["mech", "bandwidth", "sens", "grid", "gridind"])
    p.add_argument("--n-iso", dest="n_iso", type=int, default=1000)
    p.add_argument("--n-ser", dest="n_ser", type=int, default=200)
    p.add_argument("--n-boot", dest="n_boot", type=int, default=300)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    (cmd_analytic if a.cmd == "analytic" else cmd_experiment)(a)


if __name__ == "__main__":
    main()
