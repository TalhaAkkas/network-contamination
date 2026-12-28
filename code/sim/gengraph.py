#!/usr/bin/env python3
"""
gengraph.py -- generator of the synthetic graph of the internet (manuscript v0.6).

The reference graph of the manuscript (model/internet_graph_nodes.csv, model/internet_graph_edges.csv;
847 nodes, 1309 edges) was produced in December 2026 by an earlier program that was not kept. This file
was written afterwards from the layer rules of that graph: the numbers of nodes per layer and region are
those of the reference graph, and the wiring probabilities were chosen so that the expected numbers of
edges of every kind agree with it (see RULES below and `python3 gengraph.py stats`). It does not
reproduce the reference realisation edge for edge; that graph stays in the repository as it is.

Three ways to obtain a graph:
  generate(seed)                         everything is drawn: gateways, access providers, edge networks, wiring
  generate(seed, composition=nodes)      the nodes of a given graph are kept and only the wiring is drawn
  rewire(nodes, edges, seed)             degree-preserving random rewiring of a given graph (a null model
                                         that keeps every degree and destroys the hierarchy)
Options of generate: p_cloud (probability that an access provider peers directly with a cloud data centre
of its region; 0.5 in the manuscript) and gateways (None: one to three per country at random, or as in
the given composition; 1, 2 or 3: that number in every country).

Commands:
  python3 gengraph.py write --seed 1 --out some_folder      writes the two CSV files of one graph
  python3 gengraph.py stats [--n 200] [--model ../../model] layer and edge counts against the reference
Needs Python 3.9+ and NumPy only. All numbers and probabilities are illustrative choices.
"""
import argparse
import csv
import os
from collections import Counter, deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# region: (short name, lon, lat, Tier-1 networks, regional transit networks, exchange points, countries)
REGIONS = [
    ("N. America", "N. ", -101.0, 41.0, 6, 5, 3, 4),
    ("S. America", "S. ", -59.0, -16.0, 0, 3, 2, 5),
    ("Europe", "Eur", 9.0, 52.0, 6, 6, 3, 7),
    ("Africa", "Afr", 22.0, 2.0, 0, 2, 1, 6),
    ("Middle East", "Mid", 47.0, 26.0, 0, 3, 1, 5),
    ("South Asia", "Sou", 86.0, 18.0, 0, 2, 1, 3),
    ("East Asia", "Eas", 115.0, 37.0, 3, 5, 3, 5),
    ("SE Asia & Oceania", "SE ", 119.0, -15.0, 0, 3, 2, 4),
]
# six cloud providers and the regions in which each has a data centre (24 data centres)
CLOUD = {
    "H1": ["N. America", "Europe", "East Asia", "SE Asia & Oceania", "S. America"],
    "H2": ["N. America", "Europe", "East Asia", "SE Asia & Oceania", "South Asia"],
    "H3": ["N. America", "Europe", "East Asia", "Middle East"],
    "H4": ["N. America", "Europe", "East Asia"],
    "H5": ["East Asia", "SE Asia & Oceania", "South Asia"],
    "H6": ["N. America", "Europe", "Middle East", "Africa"],
}
RULES = dict(
    p_gateways=(1 / 3, 1 / 3, 1 / 3),      # one, two or three national gateways per country
    p_isps=(0.25, 0.25, 0.5),              # two, three or four access providers per country
    p_two_enterprises=0.7,                 # an access provider serves two enterprise networks, otherwise one
    p_university=0.45,                     # ... and a university
    p_gpu=0.3,                             # ... and an enterprise GPU cluster
    p_t2_second_ixp=1 / 3,                 # a regional transit network joins a second exchange point of its region
    p_gw_second_t2=0.6,                    # a gateway buys transit from a second regional network of its region
    p_gw_foreign_t2=0.1,                   # ... and from a regional network of another region
    p_isp_second_gw=0.4,                   # an access provider uses a second gateway of its country
    p_isp_ixp=0.25,                        # an access provider peers at an exchange point of its region
    p_cloud=0.5,                           # an access provider peers directly with a cloud data centre of its region
    p_multihome_enterprise=0.2,            # an enterprise network has a second access provider of its country
    p_multihome_gpu=0.3,                   # the same for an enterprise GPU cluster
)
COLS = ["id", "kind", "region", "compute", "lon", "lat", "owner", "country", "stub"]
STUB_COMPUTE = {"enterprise": "medium", "enterprise GPU": "high", "university": "high", "home": "medium",
                "mobile/IoT": "none"}


def _node(i, kind, region, compute, lon, lat, owner="", country="", stub=""):
    return dict(id=i, kind=kind, region=region, compute=compute, lon=float(lon), lat=float(lat), owner=owner,
                country=country, stub=stub)


def _core(r):
    """Tier-1 networks, regional transit networks, exchange points and cloud data centres."""
    nodes = []
    for name, ab, lon, lat, n1, n2, nx, _ in REGIONS:
        for k in range(n1):
            nodes.append(_node(f"T1-{ab[:2]}{k}", "T1", name, "none", lon + r.normal(0, 4), lat + r.normal(0, 3)))
    for name, ab, lon, lat, n1, n2, nx, _ in REGIONS:
        for k in range(nx):
            nodes.append(_node(f"IXP-{ab}{k}", "IXP", name, "none", lon + r.normal(0, 4), lat + r.normal(0, 3)))
        for k in range(n2):
            nodes.append(_node(f"T2-{ab}{k}", "T2", name, "none", lon + r.normal(0, 4), lat + r.normal(0, 3)))
    cen = {name: (lon, lat, ab) for name, ab, lon, lat, *_ in REGIONS}
    for owner, regs in CLOUD.items():
        for name in regs:
            lon, lat, ab = cen[name]
            nodes.append(_node(f"DC-{owner}-{ab}", "DC", name, "high", lon + r.normal(0, 4), lat + r.normal(0, 3), owner=owner))
    return nodes


def _countries(r, gateways):
    """National gateways, access providers and the edge networks below them."""
    nodes, c = [], 0
    for name, ab, lon, lat, n1, n2, nx, nc in REGIONS:
        for _ in range(nc):
            c += 1
            cc = f"C{c:02d}"
            clon, clat = lon + r.normal(0, 9), lat + r.normal(0, 6)

            def at():
                return clon + r.normal(0, 1.5), clat + r.normal(0, 1.5)
            ng = int(gateways) if gateways else 1 + int(r.choice(3, p=RULES["p_gateways"]))
            for g in range(ng):
                nodes.append(_node(f"GW-{cc}-{g}", "GW", name, "none", *at(), country=cc))
            for i in range(2 + int(r.choice(3, p=RULES["p_isps"]))):
                nodes.append(_node(f"ISP-{cc}-{i}", "ISP", name, "none", *at(), country=cc))
                stubs = ["enterprise"] * (2 if r.random() < RULES["p_two_enterprises"] else 1)
                if r.random() < RULES["p_gpu"]:
                    stubs.append("enterprise GPU")
                if r.random() < RULES["p_university"]:
                    stubs.append("university")
                stubs += ["home", "mobile/IoT"]
                count = Counter()
                for s in stubs:
                    pre = {"enterprise": "ENT", "enterprise GPU": "GPU", "university": "UNI", "home": "HOM", "mobile/IoT": "MOB"}[s]
                    nodes.append(_node(f"{pre}-{cc}-{i}-{count[pre]}", "STUB", name, STUB_COMPUTE[s], *at(), country=cc, stub=s))
                    count[pre] += 1
    return nodes


def _regate(r, nodes, gateways):
    """Replace the gateways of a given composition by `gateways` gateways in every country."""
    out, done = [], set()
    for n in nodes:
        if n["kind"] != "GW":
            out.append(dict(n))
            continue
        if n["country"] in done:
            continue
        done.add(n["country"])
        for g in range(int(gateways)):
            out.append(_node(f"GW-{n['country']}-{g}", "GW", n["region"], "none", float(n["lon"]) + r.normal(0, 1.5),
                             float(n["lat"]) + r.normal(0, 1.5), country=n["country"]))
    return out


def _isp_of(stub_id):
    p = stub_id.split("-")
    return f"ISP-{p[1]}-{p[2]}"


def _wire(r, nodes, p_cloud):
    kinds, regs, gw_of = {}, {}, {}
    for n in nodes:
        kinds.setdefault(n["kind"], []).append(n)
        regs.setdefault((n["kind"], n["region"]), []).append(n["id"])
        if n["kind"] == "GW":
            gw_of.setdefault(n["country"], []).append(n["id"])
    by = lambda kind: kinds.get(kind, [])                               # noqa: E731
    reg = lambda kind, region: regs.get((kind, region), [])             # noqa: E731
    edges = []

    def pick(pool, k=1, exclude=()):
        pool = [x for x in pool if x not in exclude]
        k = min(k, len(pool))
        return [pool[int(i)] for i in r.choice(len(pool), size=k, replace=False)] if k else []

    t1 = [n["id"] for n in by("T1")]
    t2_all = [n["id"] for n in by("T2")]
    for a in range(len(t1)):
        for b in range(a + 1, len(t1)):
            edges.append((t1[a], t1[b], "t1_mesh"))
    for n in by("T2"):                                    # two transit links to Tier-1 networks
        own = reg("T1", n["region"])
        for t in pick(own if own else t1, 2):
            edges.append((n["id"], t, "transit"))
        ix = pick(reg("IXP", n["region"]), 1)
        if r.random() < RULES["p_t2_second_ixp"]:
            ix += pick(reg("IXP", n["region"]), 1, exclude=ix)
        for x in ix:
            edges.append((n["id"], x, "ixp_peer"))
    for n in by("DC"):                                    # one transit link; presence at every exchange point of the region
        own = reg("T1", n["region"])
        edges.append((n["id"], pick(own if own else t1, 1)[0], "transit"))
        for x in reg("IXP", n["region"]):
            edges.append((n["id"], x, "ixp_peer"))
    for owner in CLOUD:                                   # private wide-area network: a ring per provider
        dcs = [n["id"] for n in by("DC") if n["owner"] == owner]
        for k in range(len(dcs)):
            edges.append((dcs[k], dcs[(k + 1) % len(dcs)], "cloud_wan"))
    for n in by("GW"):
        own = reg("T2", n["region"])
        ts = pick(own, 1)
        if r.random() < RULES["p_gw_second_t2"]:
            ts += pick(own, 1, exclude=ts)
        if r.random() < RULES["p_gw_foreign_t2"]:
            ts += pick(t2_all, 1, exclude=own)
        for t in ts:
            edges.append((n["id"], t, "transit"))
    isps_of = {}
    for n in by("ISP"):
        isps_of.setdefault(n["country"], []).append(n["id"])
        gws = gw_of[n["country"]]
        gs = pick(gws, 1)
        if r.random() < RULES["p_isp_second_gw"]:
            gs += pick(gws, 1, exclude=gs)
        for g in gs:
            edges.append((g, n["id"], "transit"))
        if r.random() < RULES["p_isp_ixp"]:
            edges.append((n["id"], pick(reg("IXP", n["region"]), 1)[0], "ixp_peer"))
        if r.random() < p_cloud:
            edges.append((n["id"], pick(reg("DC", n["region"]), 1)[0], "direct_peer"))
    for n in by("STUB"):
        isp = _isp_of(n["id"])
        edges.append((isp, n["id"], "access"))
        pm = {"enterprise": RULES["p_multihome_enterprise"], "enterprise GPU": RULES["p_multihome_gpu"]}.get(n["stub"], 0.0)
        if pm and r.random() < pm:
            for other in pick(isps_of[n["country"]], 1, exclude=[isp]):
                edges.append((other, n["id"], "access"))
    return [dict(source=a, target=b, kind=k) for a, b, k in edges]


def generate(seed, composition=None, p_cloud=None, gateways=None):
    """One graph: (nodes, edges) as lists of dicts with the columns of the two CSV files."""
    r = np.random.default_rng([int(seed), 20261225])
    if composition is None:
        nodes = _core(r) + _countries(r, gateways)
    else:
        nodes = _regate(r, composition, gateways) if gateways else [dict(n) for n in composition]
    edges = _wire(r, nodes, RULES["p_cloud"] if p_cloud is None else p_cloud)
    return nodes, edges


def rewire(nodes, edges, seed, swaps_per_edge=10):
    """Degree-preserving rewiring: repeated swaps of the ends of two edges, without loops or double edges.
    A swap that would disconnect the graph is not made (the graph stays connected exactly when the two ends
    of a removed edge can still reach each other), so that every network remains reachable."""
    r = np.random.default_rng([int(seed), 20261226])
    E = [(e["source"], e["target"]) for e in edges]
    adj = {n["id"]: set() for n in nodes}
    for a, b in E:
        adj[a].add(b)
        adj[b].add(a)

    def reaches(a, b):
        seen, dq = {a}, deque([a])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if v == b:
                    return True
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
        return False

    done, want = 0, swaps_per_edge * len(E)
    while done < want:
        i, j = (int(x) for x in r.integers(len(E), size=2))
        (a, b), (c, d) = E[i], E[j]
        if r.random() < 0.5:
            c, d = d, c
        if len({a, b, c, d}) < 4 or d in adj[a] or b in adj[c]:
            continue
        adj[a].discard(b), adj[b].discard(a), adj[c].discard(d), adj[d].discard(c)
        adj[a].add(d), adj[d].add(a), adj[c].add(b), adj[b].add(c)
        if not reaches(a, b):
            adj[a].discard(d), adj[d].discard(a), adj[c].discard(b), adj[b].discard(c)
            adj[a].add(b), adj[b].add(a), adj[c].add(d), adj[d].add(c)
            continue
        E[i], E[j] = (a, d), (c, b)
        done += 1
    return [dict(n) for n in nodes], [dict(source=a, target=b, kind="rewired") for a, b in E]


def eligible_connected(nodes, edges):
    """True if all networks that can run the agent (compute == 'high') lie in one connected component."""
    idx = {n["id"]: k for k, n in enumerate(nodes)}
    adj = [[] for _ in nodes]
    for e in edges:
        adj[idx[e["source"]]].append(idx[e["target"]])
        adj[idx[e["target"]]].append(idx[e["source"]])
    el = [k for k, n in enumerate(nodes) if n["compute"] == "high"]
    seen = {el[0]}
    dq = deque([el[0]])
    while dq:
        u = dq.popleft()
        for v in adj[u]:
            if v not in seen:
                seen.add(v)
                dq.append(v)
    return all(k in seen for k in el)


def origin_rule(nodes):
    """Origin of the scenario: the first university of the southernmost country of the region SE Asia and
    Oceania that has a university (the rule that gives UNI-C38-2-0 in the reference graph)."""
    lat = {}
    for n in nodes:
        if n["region"] == "SE Asia & Oceania" and n["country"]:
            lat.setdefault(n["country"], []).append(float(n["lat"]))
    uni = {}
    for n in nodes:
        if n["region"] == "SE Asia & Oceania" and n["stub"] == "university":
            uni.setdefault(n["country"], []).append(n["id"])
    if not uni:
        return None
    c = min(uni, key=lambda k: float(np.mean(lat[k])))
    return sorted(uni[c])[0]


def read_graph(model_dir):
    with open(os.path.join(model_dir, "internet_graph_nodes.csv"), encoding="utf-8") as f:
        nodes = list(csv.DictReader(f))
    with open(os.path.join(model_dir, "internet_graph_edges.csv"), encoding="utf-8") as f:
        edges = list(csv.DictReader(f))
    return nodes, edges


def write_graph(out_dir, nodes, edges):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "internet_graph_nodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(nodes)
    with open(os.path.join(out_dir, "internet_graph_edges.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["source", "target", "kind"])
        w.writeheader()
        w.writerows(edges)


def counts(nodes, edges):
    kind = {n["id"]: (n["kind"] if n["kind"] != "STUB" else "STUB") for n in nodes}
    c = Counter()
    for n in nodes:
        c["n_" + (n["kind"] if n["kind"] != "STUB" else n["stub"])] += 1
    for e in edges:
        c["e_" + "-".join(sorted((kind[e["source"]], kind[e["target"]])))] += 1
    c["nodes"], c["edges"] = len(nodes), len(edges)
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("--seed", type=int, default=1)
    w.add_argument("--out", required=True)
    w.add_argument("--composition", default=None, help="model folder whose nodes are kept (only the wiring is drawn)")
    w.add_argument("--p-cloud", dest="p_cloud", type=float, default=None)
    w.add_argument("--gateways", type=int, default=None, choices=[1, 2, 3])
    s = sub.add_parser("stats")
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--model", default=os.path.normpath(os.path.join(HERE, "..", "..", "model")))
    a = ap.parse_args()
    if a.cmd == "write":
        comp = read_graph(a.composition)[0] if a.composition else None
        nodes, edges = generate(a.seed, composition=comp, p_cloud=a.p_cloud, gateways=a.gateways)
        write_graph(a.out, nodes, edges)
        print(f"{len(nodes)} nodes, {len(edges)} edges, eligible networks connected: {eligible_connected(nodes, edges)}; "
              f"origin by rule: {origin_rule(nodes)}")
        return
    ref = counts(*read_graph(a.model))
    gen = [counts(*generate(k)) for k in range(1, a.n + 1)]
    print(f"{'quantity':28s} {'reference':>9s} {'mean':>8s} {'min':>6s} {'max':>6s}   ({a.n} generated graphs)")
    for k in sorted(ref):
        v = np.array([g[k] for g in gen], float)
        print(f"{k:28s} {ref[k]:9d} {v.mean():8.1f} {v.min():6.0f} {v.max():6.0f}")


if __name__ == "__main__":
    main()
