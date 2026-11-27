"""
protect_v2bc.py -- PROTECT + Optimizations B+C: Lazy BFS + Warm-Start MC

Combines:
  B: Memoized single-source BFS with cutoff (no APSP needed)
  C: Pilot MC (R_pilot = R // R_ratio) for sp estimation

Tiebreak logic is same Python-loop style as baseline but on BFS distances.
"""
import random
import numpy as np
import networkx as nx


def get_seeds(G, M, budget, **kwargs):
    pM         = kwargs.get('pM', 0.1)
    pT         = kwargs.get('pT', 0.1)
    R          = kwargs.get('R', 10)
    R_ratio    = kwargs.get('R_ratio', 5)
    epsilon    = kwargs.get('epsilon', 0.05)
    estimate_sp = kwargs.get('estimate_sp')
    D_M        = kwargs.get('D_M', {})
    vulnerable_set = kwargs.get('vulnerable_set', set())
    model      = kwargs.get('model', 'COICM')

    R_pilot = max(5, R // R_ratio)

    vuln_list = list(vulnerable_set)
    if not vuln_list:
        return []

    finite_dm = [d for d in D_M.values() if d < float('inf')]
    cutoff    = int(max(finite_dm)) if finite_dm else 10

    bfs_cache = {}

    def bfs_from(c):
        if c not in bfs_cache:
            bfs_cache[c] = dict(
                nx.single_source_shortest_path_length(G, c, cutoff=cutoff)
            )
        return bfs_cache[c]

    def dist(c, v):
        return bfs_from(c).get(v, float('inf'))

    candidates = set(G.nodes()) - set(M)
    D_T = {v: float('inf') for v in vuln_list}
    T   = []

    for _ in range(budget):
        sp = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=R_pilot)
        if not vulnerable_set:
            break
        min_sp = min(sp[v] for v in vuln_list)
        worst  = {v for v in vuln_list if sp[v] == min_sp}

        # Tier 1
        cnt = {c: sum(1 for v in worst if dist(c, v) <= D_M.get(v, float('inf')))
               for c in candidates}
        max_cnt = max(cnt.values()) if cnt else 0
        options = [c for c, val in cnt.items() if val == max_cnt]

        # Tier 2
        if len(options) > 1 and max_cnt == len(worst):
            nw = {v for v in vuln_list if sp[v] <= min_sp + epsilon}
            cnt2 = {c: sum(1 for v in nw if dist(c, v) <= D_M.get(v, float('inf')))
                    for c in options}
            max2 = max(cnt2.values()) if cnt2 else 0
            options = [c for c, val in cnt2.items() if val == max2]

        # Tier 3
        if len(options) > 1:
            cnt3 = {}
            for c in options:
                cnt3[c] = sum(
                    1 for v in vuln_list
                    if min(dist(c, v), D_T[v]) <= D_M.get(v, float('inf'))
                )
            max3 = max(cnt3.values()) if cnt3 else 0
            options = [c for c, val in cnt3.items() if val == max3]

        # Tier 4
        if len(options) > 1:
            avg_arr = {}
            for c in options:
                vals = [min(dist(c, v), D_T[v]) for v in vuln_list
                        if min(dist(c, v), D_T[v]) < float('inf')]
                avg_arr[c] = float(np.mean(vals)) if vals else float('inf')
            min_avg = min(avg_arr.values())
            options = [c for c, val in avg_arr.items() if val == min_avg]

        t = options[0] if options else random.choice(list(candidates))
        T.append(t)
        candidates.discard(t)
        for v in vuln_list:
            D_T[v] = min(dist(t, v), D_T[v])

    return T
