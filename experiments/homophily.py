"""
E4 - homophily sweep: how group homophily changes who is left unprotected, and
whether group-aware methods close the gap.

Graphs: homophily Barabási–Albert (legacy/experiment_v3.generate_homophily_ba, here
vectorised): n nodes, each new node attaches to m existing nodes with probability
proportional to (deg + 1) x (h if same group else 1 - h). Groups are fixed at
random with a MINORITY share of nodes in group 1. h = 0.5 is neutral, h > 0.5
homophilous, h < 0.5 heterophilous. GRAPHS graphs per h.

The true groups are the fairness groups: M placement (majority / minority /
split_prop use them), the group-aware algorithms (they read G's 'group' attribute)
and the evaluation all use them.

Per (graph, model, placement, algorithm, k): maximin, lowest-5% mean, saved
fraction, per-group saved fraction S_g, group gap max S_g - min S_g and ratio
min/max, per-group minimum and mean sp, and the minority share of the seeds.

Output: results/studies/homophily/runs.jsonl (resumable).
Summarise with experiments/summarize_studies.py.

    python experiments/homophily.py                 # full study
    python experiments/homophily.py --quick         # smoke test
"""
import argparse
import os

import networkx as nx
import numpy as np

from common import (PLACEMENTS, PREFIX_REUSABLE_ALGOS, STUDY_DIR, Net, ResultStore, Setting,
                    algo_manager, log, tail_stats)

DEFAULT_ALGOS = ["random", "topdegree", "pagerank", "fspr", "lfpr", "mf_fspr", "orf_lfpr",
                 "protect", "naive_protect", "proposed", "myopic", "fwrrs", "dp_aware_fibm",
                 "group_maximin_greedy", "cmia_o", "ftrw", "ftrw_v2", "ftrw_v3"]


def homophily_ba(n=1000, m=3, minority=0.2, h=0.5, seed=0):
    """Homophilous preferential attachment; node attribute 'group' (1 = minority)."""
    rng = np.random.default_rng(seed)
    group = (rng.random(n) < minority).astype(np.int64)
    deg = np.zeros(n)
    edges = []
    for i in range(1, n):
        pref = np.where(group[:i] == group[i], h, 1.0 - h) * (deg[:i] + 1.0)
        tot = pref.sum()
        p = pref / tot if tot > 0 else None
        targets = rng.choice(i, size=min(m, i), replace=False, p=p)
        for t in targets:
            edges.append((i, int(t)))
            deg[t] += 1
            deg[i] += 1
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(edges)
    if not nx.is_connected(G):              # keep the giant component, relabelled 0..n'-1
        G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    groups = {v: int(group[v]) for v in G}
    G = nx.convert_node_labels_to_integers(G, label_attribute="orig")
    groups = {v: groups[G.nodes[v]["orig"]] for v in G}
    nx.set_node_attributes(G, groups, "group")
    return G, groups


def assortativity(G, groups):
    same = sum(1 for u, v in G.edges() if groups[u] == groups[v])
    return same / max(1, G.number_of_edges())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--h", nargs="+", type=float, default=[0.2, 0.4, 0.5, 0.6, 0.8])
    ap.add_argument("--graphs", type=int, default=3)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--minority", type=float, default=0.2)
    ap.add_argument("--alpha", type=float, default=0.15, help="pM (= pT under COICM)")
    ap.add_argument("--models", nargs="+", default=["COICM"])
    ap.add_argument("--placements", nargs="+", default=PLACEMENTS)
    ap.add_argument("--algos", nargs="+", default=DEFAULT_ALGOS)
    ap.add_argument("--budgets", nargs="+", type=int, default=[5, 10, 20])
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(STUDY_DIR, "homophily"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.h, a.graphs, a.n, a.placements, a.budgets, a.R = [0.2, 0.8], 1, 300, ["highdeg", "minority"], [5, 10], 300
        a.algos = ["topdegree", "protect", "proposed", "cmia_o", "ftrw"]
        a.out = a.out + "_quick"

    mgr = algo_manager()
    missing = [x for x in a.algos if x not in mgr.loaded_funcs]
    if missing:
        raise SystemExit(f"unknown algorithms: {missing}")
    store = ResultStore(os.path.join(a.out, "runs.jsonl"))
    kmax = max(a.budgets)
    for h in a.h:
        for gi in range(a.graphs):
            gseed = 1000 * gi + int(round(100 * h))
            keys_left = [f"h{h}|g{gi}|n{a.n}|{mo}|{pl}|{al}|R{a.R}" for mo in a.models
                         for pl in a.placements for al in a.algos]
            if all(store.has(k) for k in keys_left):
                continue
            G, groups = homophily_ba(a.n, 3, a.minority, h, seed=gseed)
            net = Net.from_graph(f"hba_h{h}_g{gi}", G, a.alpha, groups)
            log(f"h={h} graph {gi}: n={G.number_of_nodes()} m={G.number_of_edges()} "
                f"same-group edges={assortativity(G, groups):.2f}")
            minority_nodes = {v for v, g in groups.items() if g == 1}
            for model in a.models:
                for pl in a.placements:
                    setting = None
                    for algo in a.algos:
                        key = f"h{h}|g{gi}|n{a.n}|{model}|{pl}|{algo}|R{a.R}"
                        if store.has(key):
                            continue
                        if setting is None:
                            setting = Setting(net, model, pl, R=a.R, groups=groups, place_groups=groups)
                            vul_min = sum(1 for v in setting.vuln if groups[v] == 1)
                            log(f"  {model}|{pl}: |V_vul|={len(setting.vuln)} (minority {vul_min})")
                        per_k = {}
                        try:
                            if algo in PREFIX_REUSABLE_ALGOS:
                                T_full, rt = setting.select(algo, kmax)
                                sel = {k: (T_full[:k], rt) for k in a.budgets}
                            else:
                                sel = {k: setting.select(algo, k) for k in a.budgets}
                        except Exception as e:                       # record and move on
                            log(f"    {algo}: ERROR {e!r}")
                            store.add(key, dict(h=h, graph=gi, model=model, m_mode=pl, algo=algo, error=repr(e)))
                            continue
                        for k, (T, rt) in sel.items():
                            m = setting.evaluate(T)
                            sp = setting.sp(T)
                            vul = np.array(setting.vuln)
                            g_of = np.array([groups[v] for v in vul])
                            per_group = {}
                            for g in (0, 1):
                                x = np.asarray(sp, float)[vul[g_of == g]]
                                if len(x):
                                    per_group[str(g)] = dict(min_sp=float(x.min()), mean_sp=float(x.mean()), n=int(len(x)))
                            per_k[str(k)] = dict(
                                T=T, runtime=rt, maximin=m["maximin_sp"], bottom5=m["mean_bottom_5pct"],
                                saved=m["saved_fraction"], group_saved=m["group_saved"], group_gap=m["group_gap"],
                                group_ratio=m["group_ratio"], per_group=per_group,
                                minority_seed_share=sum(1 for t in T if t in minority_nodes) / max(1, len(T)))
                        store.add(key, dict(h=h, graph=gi, n=G.number_of_nodes(), model=model, m_mode=pl, algo=algo,
                                            same_group_edges=assortativity(G, groups),
                                            n_vuln=len(setting.vuln), n_vuln_minority=vul_min, per_k=per_k))
                        r = per_k[str(kmax)]
                        log(f"    {algo:20s} k={kmax}: maximin={r['maximin']:.3f} gap={r['group_gap']:.3f} "
                            f"minority seeds={r['minority_seed_share']:.2f} rt={r['runtime']:.1f}s")
    log("done")


if __name__ == "__main__":
    main()
