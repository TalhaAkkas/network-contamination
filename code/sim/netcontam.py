#!/usr/bin/env python3
"""
netcontam.py -- stochastic simulation of network contamination on a synthetic internet graph.

Companion code of the manuscript "Network Contamination" (v0.2). Needs Python 3.9+ and NumPy only.

The engine is the one written on 9 December 2026 for the single-escape scenario (a 1 TB agent that
starts on one university network), moved into a script without change of logic or of the order of
random draws, so that `baseline` with seeds 1000..1299 regenerates the numbers of
model/escape_australia_1tb_summary.csv.

Commands (see `python3 netcontam.py -h`):
  baseline    the single-escape scenario, N independent runs
  grid        detection-speed multiplier x interruption multiplier (threshold map)
  bandwidth   usable-bandwidth share, with and without interruption of transfers
  analytic    threshold quantities for the grid and bandwidth conditions (no simulation of the graph;
              includes the Monte Carlo estimate of the network-level reproduction number R*)

All parameter values are illustrative choices, not measurements.
"""
import argparse
import csv
import heapq
import json
import math
import os
import sys
import time
from collections import deque
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ENV_OF_STUB = {"university": "university", "enterprise GPU": "enterprise"}
ENVS = ("cloud", "university", "enterprise")

DEFAULT_PAR = {
    "size_bits": 8e12,                                             # 1 TB of weights
    "K": {"cloud": 50, "university": 8, "enterprise": 2},          # eligible hosts per network
    "uplink": {"cloud": 100e9, "university": 10e9, "enterprise": 1e9},   # bit/s at the network edge
    "lan": {"cloud": 100e9, "university": 25e9, "enterprise": 10e9},     # bit/s inside the network
    "eta": 0.2,                                                    # usable share of bandwidth
    "setup_h": 0.5,                                                # set-up time after transfer, hours
    "lam": 0.5,                                                    # attempts per contaminated host per hour
    "p_local": 0.5,                                                # share of attempts aimed at the own network
    "p_succ": {"local": 0.5, "cloud": 0.05, "university": 0.25, "enterprise": 0.15},
    "eps": {"cloud": 0.5, "university": 0.05, "enterprise": 0.2, "local": 0.02},   # 1/h, by source network
    "mean_detect_h": {"cloud": 24, "university": 120, "enterprise": 72},
    "L_hops": 1.5,
    "horizon_h": 720,
    "dt_h": 1 / 6,
    "origin": "UNI-C38-2-0",
}


# ----------------------------------------------------------------------------------------------
# graph and scenario
# ----------------------------------------------------------------------------------------------
def load_graph(model_dir):
    with open(os.path.join(model_dir, "internet_graph_nodes.csv"), encoding="utf-8") as f:
        nodes = list(csv.DictReader(f))
    with open(os.path.join(model_dir, "internet_graph_edges.csv"), encoding="utf-8") as f:
        edges = list(csv.DictReader(f))
    return nodes, edges


def hop_matrix(nodes, edges, sources):
    """AS-hop distances from every source node to every source node (breadth-first search)."""
    idx = {n["id"]: k for k, n in enumerate(nodes)}
    adj = [[] for _ in nodes]
    for e in edges:
        a, b = idx[e["source"]], idx[e["target"]]
        adj[a].append(b)
        adj[b].append(a)
    src = [idx[s] for s in sources]
    D = np.zeros((len(src), len(src)))
    for r, s in enumerate(src):
        dist = [-1] * len(nodes)
        dist[s] = 0
        dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if dist[v] < 0:
                    dist[v] = dist[u] + 1
                    dq.append(v)
        D[r] = [dist[t] for t in src]
    if (D < 0).any():
        raise ValueError("graph is not connected between eligible networks")
    return D


_GRAPH_CACHE = {}


def build(model_dir, par=None, m_delta=1.0, m_eps=1.0, eta=None, horizon_h=None):
    """Arrays of one scenario. m_delta multiplies every detection-and-remediation rate, m_eps every
    interruption rate; eta overrides the usable share of bandwidth, horizon_h the simulated time."""
    par = dict(DEFAULT_PAR if par is None else par)
    if horizon_h is not None:
        par["horizon_h"] = horizon_h
    if model_dir not in _GRAPH_CACHE:
        nodes, edges = load_graph(model_dir)
        elig = [n for n in nodes if n["compute"] == "high"]
        D = hop_matrix(nodes, edges, [n["id"] for n in elig])
        _GRAPH_CACHE[model_dir] = (elig, D)
    elig, D = _GRAPH_CACHE[model_dir]
    ids = [n["id"] for n in elig]
    env = np.array(["cloud" if n["kind"] == "DC" else ENV_OF_STUB[n["stub"]] for n in elig])
    K = np.array([par["K"][e] for e in env])
    up = np.array([par["uplink"][e] for e in env])
    lan = np.array([par["lan"][e] for e in env])
    eps_src = np.array([par["eps"][e] for e in env]) * m_eps
    eps_loc = par["eps"]["local"] * m_eps
    delta = np.array([1.0 / par["mean_detect_h"][e] for e in env]) * m_delta
    psucc = np.array([par["p_succ"][e] for e in env])
    W = K[None, :] * np.exp(-(D - 1) / par["L_hops"])
    np.fill_diagonal(W, 0)
    W /= W.sum(1, keepdims=True)
    eta_ = par["eta"] if eta is None else eta
    tau_rem = par["size_bits"] / (np.minimum(up[:, None], up[None, :]) * eta_) / 3600 + par["setup_h"]
    tau_loc = par["size_bits"] / (lan * eta_) / 3600 + par["setup_h"]
    return dict(par=par, ids=ids, env=env, K=K, eps_src=eps_src, eps_loc=eps_loc, delta=delta, psucc=psucc,
                W=W, cumW=np.cumsum(W, 1), tau_rem=tau_rem, tau_loc=tau_loc, o=ids.index(par["origin"]),
                ctry=np.array([n.get("country", "") for n in elig]), reg=np.array([n["region"] for n in elig]),
                m_delta=m_delta, m_eps=m_eps, eta=eta_)


# ----------------------------------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------------------------------
def run(sc, seed, keep_tot=False):
    """One run of the stochastic model. Time step dt; attempts are Poisson per step; transfers have a
    fixed duration and an exponential time to interruption; detection is geometric per step."""
    par = sc["par"]
    K, env, o = sc["K"], sc["env"], sc["o"]
    nE = len(K)
    dt = par["dt_h"]
    T = int(par["horizon_h"] / dt)
    lam, p_local, p_loc_succ = par["lam"], par["p_local"], par["p_succ"]["local"]
    psucc, eps_src, eps_loc = sc["psucc"], sc["eps_src"], sc["eps_loc"]
    tau_rem, tau_loc, cumW = sc["tau_rem"], sc["tau_loc"], sc["cumW"]
    pdet = 1 - np.exp(-sc["delta"] * dt)

    r = np.random.default_rng(seed)
    C = np.zeros(nE, int)
    Rm = np.zeros(nE, int)
    free = K.copy()
    C[o] = 1
    free[o] -= 1
    pend = []                       # heap of (time, kind, destination); kind 1 = completes, 0 = interrupted
    first = np.full(nE, np.inf)
    first[o] = 0.0
    n_start = n_int = 0
    peak, s_peak = 1, 0
    tot = np.zeros(T + 1, int)
    tot[0] = 1
    for s in range(T):
        t = s * dt
        while pend and pend[0][0] <= t:
            _, kind, j = heapq.heappop(pend)
            if kind == 1:
                C[j] += 1
                if first[j] == np.inf:
                    first[j] = t
            else:
                free[j] += 1
        act = np.nonzero(C)[0]
        for i in act:
            na = r.poisson(lam * C[i] * dt)
            for _ in range(na):
                if free[i] > 0 and r.random() < p_local:
                    j, p, tau, e = i, p_loc_succ, tau_loc[i], eps_loc
                else:
                    j = int(np.searchsorted(cumW[i], r.random() * cumW[i, -1]))
                    p, tau, e = psucc[j], tau_rem[i, j], eps_src[i]
                if free[j] > 0 and r.random() < p:
                    free[j] -= 1
                    n_start += 1
                    ti = r.exponential(1 / e) if e > 0 else np.inf
                    if ti < tau:
                        heapq.heappush(pend, (t + ti, 0, j))
                        n_int += 1
                    else:
                        heapq.heappush(pend, (t + tau, 1, j))
        rem = r.binomial(C[act], pdet[act])
        C[act] -= rem
        Rm[act] += rem
        tot[s + 1] = C.sum()
        if tot[s + 1] > peak:
            peak, s_peak = int(tot[s + 1]), s + 1
        if tot[s + 1] == 0 and not pend:
            break
    other = np.arange(nE) != o
    ev = np.isfinite(first)
    t_esc = first[other].min()
    cloud = env == "cloud"
    out = dict(seed=seed, escaped=bool(np.isfinite(t_esc)), t_escape=float(t_esc),
               t_first_cloud=float(first[cloud].min()), reached_cloud=bool(ev[cloud].any()),
               other_region=bool(ev[sc["reg"] != sc["reg"][o]].any()),
               peak=int(peak), t_peak=float(s_peak * dt), ever_hosts=int(Rm.sum() + C.sum()),
               nets_ever=int(ev.sum()), n_start=int(n_start), n_int=int(n_int), end_C=int(C.sum()),
               extinct=bool(C.sum() == 0 and not pend))
    if keep_tot:
        out["tot"] = tot
        out["first"] = first
    return out


def isolated(sc, i, seed, horizon_h=20000.0):
    """A single network i seeded with one contaminated host and cut off from all others. Returns the
    number of attempts that the engine would have aimed at other networks (B), the number of hosts of
    the network that were ever contaminated, and the total contaminated host-hours."""
    par = sc["par"]
    dt = par["dt_h"]
    lam, p_local, p_loc_succ = par["lam"], par["p_local"], par["p_succ"]["local"]
    Ki, tau, e = int(sc["K"][i]), sc["tau_loc"][i], sc["eps_loc"]
    pdet = 1 - math.exp(-sc["delta"][i] * dt)
    r = np.random.default_rng(seed)
    C, free, ever, B, hh = 1, Ki - 1, 1, 0, 0.0
    pend = []
    for s in range(int(horizon_h / dt)):
        t = s * dt
        while pend and pend[0][0] <= t:
            _, kind = heapq.heappop(pend)
            if kind == 1:
                C += 1
                ever += 1
            else:
                free += 1
        if C:
            na = r.poisson(lam * C * dt)
            for _ in range(na):
                if free > 0 and r.random() < p_local:
                    if r.random() < p_loc_succ:
                        free -= 1
                        ti = r.exponential(1 / e) if e > 0 else np.inf
                        heapq.heappush(pend, (t + ti, 0) if ti < tau else (t + tau, 1))
                else:
                    B += 1
            hh += C * dt
            C -= r.binomial(C, pdet)
        if C == 0 and not pend:
            break
    return B, ever, hh


# ----------------------------------------------------------------------------------------------
# threshold quantities
# ----------------------------------------------------------------------------------------------
def completion(sc):
    """Probability that a transfer runs to its end: exp(-eps * tau), remote (matrix) and local (vector)."""
    return np.exp(-sc["eps_src"][:, None] * sc["tau_rem"]), np.exp(-sc["eps_loc"] * sc["tau_loc"])


def mean_life(sc):
    """Mean contaminated time of a host in the time-stepped engine. Detection is tested once per step, so
    the time is dt times a geometric number of steps: dt / (1 - exp(-delta dt)), which tends to 1/delta
    as dt -> 0 and exceeds it by about dt/2."""
    dt = sc["par"]["dt_h"]
    return dt / (1 - np.exp(-sc["delta"] * dt))


def host_ngm(sc):
    """Host-level next-generation matrix M[i, j]: expected number of hosts of network j contaminated by one
    contaminated host of network i while every host is susceptible."""
    par = sc["par"]
    q_rem, q_loc = completion(sc)
    life = mean_life(sc)
    M = par["lam"] * (1 - par["p_local"]) * sc["W"] * sc["psucc"][None, :] * q_rem * life[:, None]
    M[np.diag_indices_from(M)] = par["lam"] * par["p_local"] * par["p_succ"]["local"] * q_loc * life
    return M


def net_bound(sc):
    """Upper bound on the network-level next-generation matrix: every host of network i is contaminated once
    and aims all its attempts at other networks for its whole contaminated time."""
    par = sc["par"]
    q_rem, _ = completion(sc)
    return sc["K"][:, None] * par["lam"] * sc["W"] * sc["psucc"][None, :] * q_rem * mean_life(sc)[:, None]


def spectral_radius(M):
    return float(np.max(np.abs(np.linalg.eigvals(M))))


def net_mc(sc, n_iso=2000, seed0=500000):
    """Monte Carlo estimate of the network-level next-generation matrix and of the probability that the
    outbreak stays inside the origin network. One isolated-network ensemble per network type."""
    q_rem, _ = completion(sc)
    s_pair = sc["W"] * sc["psucc"][None, :] * q_rem          # completed remote copies per remote attempt
    Bmean = np.zeros(len(sc["K"]))
    stats = {}
    B_origin = None
    for k, e in enumerate(ENVS):
        i = int(np.where(sc["env"] == e)[0][0])
        res = np.array([isolated(sc, i, seed0 + 100000 * k + n) for n in range(n_iso)], float)
        Bmean[sc["env"] == e] = res[:, 0].mean()
        stats[e] = dict(B_mean=float(res[:, 0].mean()), ever_mean=float(res[:, 1].mean()),
                        host_hours_mean=float(res[:, 2].mean()))
        if e == sc["env"][sc["o"]]:
            B_origin = res[:, 0]
    Mnet = Bmean[:, None] * s_pair
    s_o = float(s_pair[sc["o"]].sum())
    p_contained = float(np.mean((1 - s_o) ** B_origin))
    return Mnet, p_contained, stats


# ----------------------------------------------------------------------------------------------
# job runner with progress
# ----------------------------------------------------------------------------------------------
_W = {}


def _job(job):
    model_dir, key, seed, keep = job
    if key not in _W:
        _W.clear()
        _W[key] = build(model_dir, m_delta=key[0], m_eps=key[1], eta=key[2], horizon_h=key[3])
    res = run(_W[key], seed, keep_tot=keep)
    res["m_delta"], res["m_eps"], res["eta"], res["horizon_h"] = key
    return res


def run_jobs(jobs, workers, label):
    t0 = time.time()
    out = []
    n = len(jobs)
    step = max(1, n // 40)
    print(f"[{label}] {n} runs on {workers} worker(s)", flush=True)
    with Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(_job, jobs, chunksize=4), 1):
            out.append(res)
            if k % step == 0 or k == n:
                el = time.time() - t0
                print(f"[{label}] {k}/{n} runs  elapsed {el/60:.1f} min  remaining ~{el/k*(n-k)/60:.1f} min", flush=True)
    return out


SCALARS = ["m_delta", "m_eps", "eta", "horizon_h", "seed", "escaped", "t_escape", "reached_cloud", "t_first_cloud", "other_region",
           "peak", "t_peak", "ever_hosts", "nets_ever", "n_start", "n_int", "end_C", "extinct"]


def write_runs(path, res):
    res = sorted(res, key=lambda d: (d["m_delta"], d["m_eps"], -d["eta"], d["seed"]))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(SCALARS)
        for d in res:
            w.writerow([d[k] for k in SCALARS])
    return res


def summarise(rows, nE, n_hosts):
    esc = np.array([d["escaped"] for d in rows])
    te = np.array([d["t_escape"] for d in rows])[esc]
    tc = np.array([d["t_first_cloud"] for d in rows])
    tc = tc[np.isfinite(tc)]
    st = sum(d["n_start"] for d in rows)
    major = np.array([d["nets_ever"] >= 0.1 * nE for d in rows])
    return dict(runs=len(rows), p_escape=float(esc.mean()), p_major=float(major.mean()),
                p_reached_cloud=float(np.mean([d["reached_cloud"] for d in rows])),
                p_other_region=float(np.mean([d["other_region"] for d in rows])),
                median_h_to_escape=float(np.median(te)) if len(te) else float("nan"),
                median_h_to_first_cloud=float(np.median(tc)) if len(tc) else float("nan"),
                median_peak_hosts=float(np.median([d["peak"] for d in rows])),
                median_day_of_peak=float(np.median([d["t_peak"] for d in rows]) / 24),
                median_hosts_ever=float(np.median([d["ever_hosts"] for d in rows])),
                mean_hosts_ever=float(np.mean([d["ever_hosts"] for d in rows])),
                median_nets_ever=float(np.median([d["nets_ever"] for d in rows])),
                share_transfers_interrupted=float(sum(d["n_int"] for d in rows) / st) if st else float("nan"),
                share_active_day30=float(np.mean([d["end_C"] > 0 for d in rows])),
                eligible_hosts=int(n_hosts), eligible_networks=int(nE))


def write_summary(path, groups):
    keys = list(groups[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for g in groups:
            w.writerow([g[k] for k in keys])


# ----------------------------------------------------------------------------------------------
# commands
# ----------------------------------------------------------------------------------------------
def cmd_baseline(a):
    sc = build(a.model)
    key = (1.0, 1.0, sc["eta"], sc["par"]["horizon_h"])
    res = run_jobs([(a.model, key, a.seed0 + s, True) for s in range(a.runs)], a.workers, "baseline")
    res = write_runs(os.path.join(a.out, "baseline_runs.csv"), res)
    np.savez_compressed(os.path.join(a.out, "baseline_curves.npz"), tot=np.array([d["tot"] for d in res]),
                        first=np.array([d["first"] for d in res]), dt_h=sc["par"]["dt_h"],
                        env=sc["env"], ids=np.array(sc["ids"]))
    g = summarise(res, len(sc["K"]), sc["K"].sum())
    write_summary(os.path.join(a.out, "baseline_summary.csv"), [g])
    for k, v in g.items():
        print(f"  {k}: {v}")


def cmd_grid(a):
    jobs, keys = [], []
    eta, hz = DEFAULT_PAR["eta"], DEFAULT_PAR["horizon_h"]
    for md in a.m_delta:
        for me in a.m_eps:
            keys.append((md, me, eta, hz))
            jobs += [(a.model, (md, me, eta, hz), a.seed0 + s, False) for s in range(a.runs)]
    res = write_runs(os.path.join(a.out, "grid_runs.csv"), run_jobs(jobs, a.workers, "grid"))
    sc = build(a.model)
    groups = []
    for key in keys:
        rows = [d for d in res if (d["m_delta"], d["m_eps"], d["eta"], d["horizon_h"]) == key]
        groups.append(dict(m_delta=key[0], m_eps=key[1], **summarise(rows, len(sc["K"]), sc["K"].sum())))
    write_summary(os.path.join(a.out, "grid_summary.csv"), groups)


def cmd_bandwidth(a):
    jobs, keys = [], []
    for me in a.m_eps:
        for eta in a.eta:
            keys.append((a.m_delta, me, eta, a.horizon))
            jobs += [(a.model, (a.m_delta, me, eta, a.horizon), a.seed0 + s, False) for s in range(a.runs)]
    res = write_runs(os.path.join(a.out, "bandwidth_runs.csv"), run_jobs(jobs, a.workers, "bandwidth"))
    sc = build(a.model)
    groups = []
    for key in keys:
        rows = [d for d in res if (d["m_delta"], d["m_eps"], d["eta"], d["horizon_h"]) == key]
        groups.append(dict(m_delta=key[0], m_eps=key[1], eta=key[2], horizon_h=key[3], **summarise(rows, len(sc["K"]), sc["K"].sum())))
    write_summary(os.path.join(a.out, "bandwidth_summary.csv"), groups)


def _analytic(job):
    model_dir, md, me, eta, n_iso = job
    sc = build(model_dir, m_delta=md, m_eps=me, eta=eta)
    Mnet, p_cont, st = net_mc(sc, n_iso=n_iso)
    Mb = net_bound(sc)
    rb = spectral_radius(Mb)
    nets_bound = float(np.linalg.solve(np.eye(len(Mb)) - Mb, np.ones(len(Mb)))[sc["o"]]) if rb < 1 else float("inf")
    return dict(m_delta=md, m_eps=me, eta=sc["eta"], R0_host=spectral_radius(host_ngm(sc)),
                R_net_bound=rb, expected_nets_bound=nets_bound, R_star_mc=spectral_radius(Mnet),
                p_contained_origin=p_cont, B_cloud=st["cloud"]["B_mean"], B_university=st["university"]["B_mean"],
                B_enterprise=st["enterprise"]["B_mean"], ever_cloud=st["cloud"]["ever_mean"],
                ever_university=st["university"]["ever_mean"], ever_enterprise=st["enterprise"]["ever_mean"])


def cmd_analytic(a):
    eta0 = DEFAULT_PAR["eta"]
    jobs = [(a.model, md, me, eta0, a.n_iso) for md in a.m_delta for me in a.m_eps]
    jobs += [(a.model, a.m_delta_bw, me, eta, a.n_iso) for me in a.m_eps_bw for eta in a.eta]
    t0 = time.time()
    out = []
    print(f"[analytic] {len(jobs)} conditions, {a.n_iso} isolated-network runs per network type", flush=True)
    with Pool(a.workers) as pool:
        for k, res in enumerate(pool.imap(_analytic, jobs), 1):
            out.append(res)
            el = time.time() - t0
            print(f"[analytic] {k}/{len(jobs)} conditions  elapsed {el/60:.1f} min  remaining ~{el/k*(len(jobs)-k)/60:.1f} min", flush=True)
    write_summary(os.path.join(a.out, "analytic.csv"), out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.normpath(os.path.join(HERE, "..", "..", "model")),
                    help="folder with internet_graph_nodes.csv and internet_graph_edges.csv")
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "sim_out"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline")
    b.add_argument("--runs", type=int, default=300)
    b.add_argument("--seed0", type=int, default=1000)
    g = sub.add_parser("grid")
    g.add_argument("--m-delta", dest="m_delta", type=float, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16])
    g.add_argument("--m-eps", dest="m_eps", type=float, nargs="+", default=[1, 4, 8, 16, 32, 64])
    g.add_argument("--runs", type=int, default=60)
    g.add_argument("--seed0", type=int, default=20000)
    w = sub.add_parser("bandwidth")
    w.add_argument("--eta", type=float, nargs="+", default=[0.2, 0.05, 0.02, 0.01])
    w.add_argument("--m-eps", dest="m_eps", type=float, nargs="+", default=[0.0, 1.0, 8.0])
    w.add_argument("--m-delta", dest="m_delta", type=float, default=3.0)
    w.add_argument("--horizon", type=float, default=2160.0, help="simulated hours")
    w.add_argument("--runs", type=int, default=60)
    w.add_argument("--seed0", type=int, default=40000)
    n = sub.add_parser("analytic")
    n.add_argument("--m-delta", dest="m_delta", type=float, nargs="+", default=[1, 2, 3, 4, 6, 8, 12, 16])
    n.add_argument("--m-eps", dest="m_eps", type=float, nargs="+", default=[1, 4, 8, 16, 32, 64])
    n.add_argument("--eta", type=float, nargs="+", default=[0.2, 0.1, 0.05, 0.02, 0.01])
    n.add_argument("--m-eps-bw", dest="m_eps_bw", type=float, nargs="+", default=[0.0, 1.0, 8.0])
    n.add_argument("--m-delta-bw", dest="m_delta_bw", type=float, default=3.0)
    n.add_argument("--n-iso", dest="n_iso", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"baseline": cmd_baseline, "grid": cmd_grid, "bandwidth": cmd_bandwidth, "analytic": cmd_analytic}[a.cmd](a)


if __name__ == "__main__":
    main()
