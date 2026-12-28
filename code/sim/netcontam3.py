#!/usr/bin/env python3
"""
netcontam3.py -- sensitivity of the simulations to the graph (manuscript v0.6).

netcontam.py and netcontam2.py are left unchanged. This file runs their engines on graphs drawn by
gengraph.py and on the reference graph of the manuscript:

  ensemble   threshold quantities and outcomes (mechanics M0, 30 days) for four conditions of the
             threshold map, (m_delta, m_eps) = (1,1), (4,1), (8,1), (8,8), on
               reference                the reference graph
               wiring                   30 graphs with the nodes of the reference graph and a new wiring
               full                     30 graphs drawn anew (gateways, access providers, edge networks, wiring)
               no cloud peering         10 graphs, wiring with p_cloud = 0
               cloud peering for all    10 graphs, wiring with p_cloud = 1
               one gateway              10 graphs, one national gateway in every country
               three gateways           10 graphs, three national gateways in every country
               rewired                  10 degree-preserving rewirings of the reference graph
  bwgraphs   the bandwidth comparison (m_delta = 3, no interruption, 90 days, usable share 0.2 and 0.01,
             mechanics M0 and M2) on the reference graph and on the first 10 graphs of the set `wiring`

The number of attempts B_i that an isolated outbreak aims at other networks does not depend on the graph
for parallel sources; it is estimated once per condition and type of network (n_iso runs) and combined
with the pair success of each graph to give the network-level reproduction number R*.
Needs Python 3.9+ and NumPy only. All parameter values are illustrative choices, not measurements.
"""
import argparse
import csv
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gengraph as gg  # noqa: E402
import netcontam as nc  # noqa: E402
import netcontam2 as n2  # noqa: E402

SETS = [
    ("reference", 1, dict(kind="reference")),
    ("wiring", 30, dict(kind="gen", composition=True)),
    ("full", 30, dict(kind="gen", composition=False)),
    ("no cloud peering", 10, dict(kind="gen", composition=True, p_cloud=0.0)),
    ("cloud peering for all", 10, dict(kind="gen", composition=True, p_cloud=1.0)),
    ("one gateway", 10, dict(kind="gen", composition=True, gateways=1)),
    ("three gateways", 10, dict(kind="gen", composition=True, gateways=3)),
    ("rewired", 10, dict(kind="rewire")),
]
CONDS = [(1.0, 1.0), (4.0, 1.0), (8.0, 1.0), (8.0, 8.0)]
BW = [(m, eta) for m in ("M0", "M2") for eta in (0.2, 0.01)]
BW_MDELTA, BW_MEPS, BW_HORIZON = 3.0, 0.0, 2160.0

_G = {}


def specs(names=None, limit=None):
    out = []
    for s, (name, n, opt) in enumerate(SETS):
        if names and name not in names:
            continue
        for k in range(1, (min(n, limit) if limit else n) + 1):
            out.append(dict(set=name, k=k, gseed=1000 * s + k, index=100 * s + k, **opt))
    return out


def graph(model_dir, sp):
    """Scenario key of a graph; the graph is drawn (or read), and its hop distances are put into the cache
    of netcontam.py under that key, so that nc.build and n2.build2 can be used unchanged."""
    key = f"{sp['set']}#{sp['k']}"
    if key in _G:
        return _G[key]
    ref_nodes, ref_edges = gg.read_graph(model_dir)
    seed = sp["gseed"]
    if sp["kind"] == "reference":
        nodes, edges = ref_nodes, ref_edges
    elif sp["kind"] == "rewire":
        while True:
            nodes, edges = gg.rewire(ref_nodes, ref_edges, seed)
            if gg.eligible_connected(nodes, edges):
                break
            seed += 10000
    else:
        nodes, edges = gg.generate(seed, composition=ref_nodes if sp["composition"] else None,
                                   p_cloud=sp.get("p_cloud"), gateways=sp.get("gateways"))
    elig = [n for n in nodes if n["compute"] == "high"]
    D = nc.hop_matrix(nodes, edges, [n["id"] for n in elig])
    nc._GRAPH_CACHE[key] = (elig, D)
    if sp["kind"] != "gen" or sp["composition"]:
        origin = nc.DEFAULT_PAR["origin"]
    else:                               # a graph drawn anew: the rule that gives the origin of the reference graph
        origin = gg.origin_rule(nodes) or sorted(n["id"] for n in nodes if n["stub"] == "university")[0]
    if len(_G) > 8:
        for old in list(_G)[:4]:
            nc._GRAPH_CACHE.pop(old, None)
            _G.pop(old)
    _G[key] = dict(key=key, origin=origin, seed=seed, n_nodes=len(nodes), n_edges=len(edges))
    return _G[key]


def scenario(model_dir, sp, md, me):
    g = graph(model_dir, sp)
    return nc.build(g["key"], par=dict(nc.DEFAULT_PAR, origin=g["origin"]), m_delta=md, m_eps=me)


_W = {}


def _job(job):
    model_dir, sp, md, me, seed = job
    key = (sp["set"], sp["k"], md, me)
    if key not in _W:
        _W.clear()
        _W[key] = scenario(model_dir, sp, md, me)
    res = nc.run(_W[key], seed)
    res.update(set=sp["set"], graph=sp["k"], m_delta=md, m_eps=me)
    return res


def _job_bw(job):
    model_dir, sp, mech, eta, seed = job
    key = (sp["set"], sp["k"], mech, eta)
    if key not in _W:
        _W.clear()
        g = graph(model_dir, sp)
        _W[key] = n2.build2(g["key"], m_delta=BW_MDELTA, m_eps=BW_MEPS, eta=eta, horizon_h=BW_HORIZON)
    res = n2.run2(_W[key], seed, n2.MECH[mech])
    res.update(set=sp["set"], graph=sp["k"], mech=mech, eta=eta)
    return res


def _iso(job):
    model_dir, md, me, e, n0, n1 = job
    sc = nc.build(model_dir, m_delta=md, m_eps=me)
    i = int(np.where(sc["env"] == e)[0][0])
    k = nc.ENVS.index(e)
    return md, me, e, [nc.isolated(sc, i, 500000 + 100000 * k + n)[0] for n in range(n0, n1)]


def pool_run(fn, jobs, workers, label, chunksize=4):
    t0 = time.time()
    out, n = [], len(jobs)
    step = max(1, n // 50)
    print(f"[{label}] {n} runs on {workers} worker(s)", flush=True)
    with Pool(workers) as pool:
        for k, res in enumerate(pool.imap_unordered(fn, jobs, chunksize=chunksize), 1):
            out.append(res)
            if k % step == 0 or k == n:
                el = time.time() - t0
                print(f"[{label}] {k}/{n}  elapsed {el/60:.1f} min  remaining ~{el/k*(n-k)/60:.1f} min", flush=True)
    return out


def write_csv(path, rows):
    keys = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for d in rows:
            w.writerow([d[k] for k in keys])


def cmd_ensemble(a):
    sps = specs(a.sets, a.limit)
    # attempts aimed outside by an isolated outbreak, per condition and type of network (graph-independent)
    chunk = max(1, a.n_iso // (2 * a.workers))
    jobs = [(a.model, md, me, e, n0, min(a.n_iso, n0 + chunk)) for md, me in CONDS for e in nc.ENVS
            for n0 in range(0, a.n_iso, chunk)]
    B = {}
    for md, me, e, b in pool_run(_iso, jobs, a.workers, "isolated", chunksize=1):
        B.setdefault((md, me, e), []).extend(b)
    B = {k: np.array(v, float) for k, v in B.items()}
    # simulation
    jobs = []
    for sp in sps:
        for c, (md, me) in enumerate(CONDS):
            s0 = a.seed0 + 100000 * sp["index"] + 1000 * c
            jobs += [(a.model, sp, md, me, s0 + s) for s in range(a.runs)]
    res = pool_run(_job, jobs, a.workers, "ensemble")
    res.sort(key=lambda d: (d["set"], d["graph"], d["m_delta"], d["m_eps"], d["seed"]))
    cols = ["set", "graph", "m_delta", "m_eps", "seed", "escaped", "t_escape", "reached_cloud", "peak", "t_peak",
            "ever_hosts", "nets_ever", "n_start", "n_int", "end_C"]
    write_csv(os.path.join(a.out, "ensemble_runs.csv"), [{k: d[k] for k in cols} for d in res])
    # threshold quantities and summary per graph and condition
    rows = []
    for sp in sps:
        g = graph(a.model, sp)
        for md, me in CONDS:
            sc = scenario(a.model, sp, md, me)
            _, D = nc._GRAPH_CACHE[g["key"]]
            off = D[~np.eye(len(D), dtype=bool)]
            env, o, nE = sc["env"], sc["o"], len(sc["K"])
            q_rem, _ = nc.completion(sc)
            S = sc["W"] * sc["psucc"][None, :] * q_rem
            Bm = np.array([B[(md, me, e)].mean() for e in env])
            Mnet = Bm[:, None] * S
            rs = nc.spectral_radius(Mnet)
            Mb = nc.net_bound(sc)
            rb = nc.spectral_radius(Mb)
            one = np.ones(nE)
            x = [d for d in res if d["set"] == sp["set"] and d["graph"] == sp["k"] and d["m_delta"] == md and d["m_eps"] == me]
            nets = np.array([d["nets_ever"] for d in x], float)
            thr = math.ceil(0.1 * nE - 1e-9)
            kl, n = int((nets >= thr).sum()), len(x)
            lo, hi = n2.wilson(kl, n)
            rows.append(dict(
                set=sp["set"], graph=sp["k"], graph_seed=g["seed"], origin=g["origin"], n_nodes=g["n_nodes"],
                n_edges=g["n_edges"], n_eligible=nE, n_hosts=int(sc["K"].sum()),
                n_cloud=int((env == "cloud").sum()), n_university=int((env == "university").sum()),
                n_enterprise=int((env == "enterprise").sum()),
                hop_mean=float(off.mean()), hop_median=float(np.median(off)), hop_max=float(off.max()),
                origin_share_cloud=float(sc["W"][o, env == "cloud"].sum()),
                m_delta=md, m_eps=me, R0_host=nc.spectral_radius(nc.host_ngm(sc)), R_net_bound=rb,
                expected_nets_bound=float(np.linalg.solve(np.eye(nE) - Mb, one)[o]) if rb < 1 else float("inf"),
                R_star=rs, branching_nets=float(np.linalg.solve(np.eye(nE) - Mnet, one)[o]) if rs < 1 else float("inf"),
                p_contained_branching=float(np.mean((1 - S[o].sum()) ** B[(md, me, env[o])])),
                runs=n, large_threshold=thr, p_escape=float(np.mean([d["escaped"] for d in x])),
                p_large=kl / n, p_large_lo=lo, p_large_hi=hi, mean_nets=float(nets.mean()),
                se_nets=float(nets.std(ddof=1) / math.sqrt(n)),
                mean_hosts=float(np.mean([d["ever_hosts"] for d in x]))))
    write_csv(os.path.join(a.out, "ensemble_graphs.csv"), rows)
    write_csv(os.path.join(a.out, "ensemble_isolated.csv"),
              [dict(m_delta=k[0], m_eps=k[1], type=k[2], n_iso=len(v), B_mean=float(v.mean()),
                    B_se=float(v.std(ddof=1) / math.sqrt(len(v)))) for k, v in sorted(B.items())])
    print(f"[ensemble] {len(sps)} graphs, {len(rows)} graph-conditions written", flush=True)


def cmd_bwgraphs(a):
    sps = specs(["reference", "wiring"], a.limit if a.limit else 10)
    jobs = []
    for sp in sps:
        for c, (mech, eta) in enumerate(BW):
            s0 = a.seed0 + 100000 * sp["index"] + 1000 * c
            jobs += [(a.model, sp, mech, eta, s0 + s) for s in range(a.runs)]
    res = pool_run(_job_bw, jobs, a.workers, "bwgraphs", chunksize=2)
    res.sort(key=lambda d: (d["set"], d["graph"], d["mech"], -d["eta"], d["seed"]))
    cols = ["set", "graph", "mech", "eta"] + n2.RUN_COLS
    write_csv(os.path.join(a.out, "bwgraphs_runs.csv"), [{k: d[k] for k in cols} for d in res])
    rows = []
    for sp in sps:
        for mech, eta in BW:
            x = [d for d in res if d["set"] == sp["set"] and d["graph"] == sp["k"] and d["mech"] == mech and d["eta"] == eta]
            nets = np.array([d["nets_ever"] for d in x], float)
            kl, n = int((nets >= 12).sum()), len(x)
            lo, hi = n2.wilson(kl, n)
            big = nets >= 12
            tp = np.array([d["t_peak"] for d in x])[big] / 24
            rows.append(dict(set=sp["set"], graph=sp["k"], mech=mech, eta=eta, m_delta=BW_MDELTA, m_eps=BW_MEPS,
                             horizon_h=BW_HORIZON, runs=n, p_escape=float(np.mean([d["escaped"] for d in x])),
                             p_large=kl / n, p_large_lo=lo, p_large_hi=hi, mean_nets=float(nets.mean()),
                             median_day_of_peak_large=float(np.median(tp)) if big.sum() >= 10 else float("nan")))
    write_csv(os.path.join(a.out, "bwgraphs_summary.csv"), rows)
    print(f"[bwgraphs] {len(rows)} graph-conditions written", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.normpath(os.path.join(HERE, "..", "..", "model")))
    ap.add_argument("--out", default=os.path.join(os.getcwd(), "sim_out_v06"))
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("ensemble")
    e.add_argument("--runs", type=int, default=60)
    e.add_argument("--seed0", type=int, default=6000000)
    e.add_argument("--n-iso", dest="n_iso", type=int, default=2000)
    e.add_argument("--sets", nargs="+", default=None)
    e.add_argument("--limit", type=int, default=None, help="at most this many graphs per set (for a quick test)")
    b = sub.add_parser("bwgraphs")
    b.add_argument("--runs", type=int, default=60)
    b.add_argument("--seed0", type=int, default=7000000)
    b.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"ensemble": cmd_ensemble, "bwgraphs": cmd_bwgraphs}[a.cmd](a)


if __name__ == "__main__":
    main()
