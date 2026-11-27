"""Test ARGUS v5b (balanced Tier 3) and v5c (Tier 3 + CVaR-only lookahead) on the 4 hard loss configs"""
import os, sys, time
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import numpy as np
import networkx as nx
import importlib.util
from collections import deque
from experiment_argus import preprocess, make_est_fn, load_networks
from placem import place_m
from sim_engine import GraphCSR, estimate_sp_engine


def _bfs(adj, source, cutoff):
    dist = {source: 0}
    q = deque([source])
    while q:
        u = q.popleft()
        d = dist[u]
        if d < cutoff:
            for v in adj[u]:
                if v not in dist:
                    dist[v] = d + 1
                    q.append(v)
    return dist


def argus_v5_variant(G, M, budget, mode='balanced_t3', **kwargs):
    pM             = float(kwargs.get('pM', 0.1))
    pT             = float(kwargs.get('pT', 0.1))
    R              = int(kwargs.get('R', 30))
    epsilon        = float(kwargs.get('epsilon', 0.05))
    model          = kwargs.get('model', 'COICM')
    estimate_sp    = kwargs.get('estimate_sp')
    D_M            = kwargs.get('D_M', {})
    vulnerable_set = kwargs.get('vulnerable_set', set())

    vuln_list = list(vulnerable_set)
    if not vuln_list or budget == 0:
        return []

    candidates = set(G.nodes()) - set(M)
    adj = {u: list(G.neighbors(u)) for u in G.nodes()}
    dm_finite = {v: int(D_M[v]) for v in vuln_list if D_M.get(v, float('inf')) < float('inf')}
    max_cutoff = max(dm_finite.values()) if dm_finite else 6
    deg_map = dict(G.degree())
    D_T = {v: float('inf') for v in vuln_list}
    T = []

    for _step in range(budget):
        if not candidates:
            break

        sp_dict = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=R)
        min_sp     = min(sp_dict.get(v, 1.0) for v in vuln_list)
        worst      = {v for v in vuln_list if sp_dict.get(v, 1.0) <= min_sp + 1e-9}
        next_worst = {v for v in vuln_list if sp_dict.get(v, 1.0) <= min_sp + epsilon}

        # Tier 1: binary coverage of worst nodes
        cnt1 = {}
        for v in worst:
            cut = dm_finite.get(v)
            if cut is None:
                continue
            dists = _bfs(adj, v, cut)
            for c, d in dists.items():
                if c in candidates:
                    cnt1[c] = cnt1.get(c, 0) + 1

        if not cnt1:
            best_c = max(candidates, key=lambda c: deg_map.get(c, 0))
        else:
            max_cnt1 = max(cnt1.values())
            options  = [c for c, val in cnt1.items() if val == max_cnt1]

            # Tier 2: binary coverage of next_worst
            if len(options) > 1 and max_cnt1 == len(worst):
                cnt2 = {}
                for v in next_worst:
                    cut = dm_finite.get(v)
                    if cut is None:
                        continue
                    dists = _bfs(adj, v, cut)
                    for c in options:
                        if c in dists:
                            cnt2[c] = cnt2.get(c, 0) + 1
                if cnt2:
                    max_cnt2 = max(cnt2.get(c, 0) for c in options)
                    options  = [c for c in options if cnt2.get(c, 0) == max_cnt2]

            # Tier 3
            if len(options) > 1:
                if len(options) > 100:
                    options = sorted(options, key=lambda c: deg_map.get(c, 0), reverse=True)[:100]

                cnt3 = {}
                for c in options:
                    c_dists = _bfs(adj, c, max_cutoff)
                    bin_cov = 0
                    prob_cov = 0.0
                    inv_cov = 0.0
                    for v in vuln_list:
                        cut = dm_finite.get(v)
                        if cut is None:
                            continue
                        bd = min(c_dists.get(v, float('inf')), D_T.get(v, float('inf')))
                        if bd <= cut:
                            bin_cov += 1
                            prob_cov += pT ** bd
                            inv_cov += 1.0 / (1.0 + bd)
                    if mode == 'balanced_t3':
                        # Binary coverage primary, harmonic/probabilistic tiebreak
                        cnt3[c] = bin_cov + 0.05 * inv_cov
                    elif mode == 'cvar_lookahead':
                        cnt3[c] = bin_cov + 0.05 * inv_cov

                if mode == 'cvar_lookahead' and len(options) > 1:
                    pool = sorted(options, key=lambda c: (cnt3[c], deg_map.get(c, 0)), reverse=True)[:4]
                    best_c = pool[0]
                    best_obj = (-1.0, -1.0)
                    tail_k = max(10, min(50, len(vuln_list) // 20))
                    for c in pool:
                        sp_c = estimate_sp(G, M, set(T) | {c}, model_type=model, pM=pM, pT=pT, R_runs=max(40, R))
                        vals = np.array([sp_c.get(v, 1.0) for v in vuln_list])
                        tail_mean = float(np.partition(vals, tail_k - 1)[:tail_k].mean())
                        avg_c = float(vals.mean())
                        obj = (tail_mean + 0.2 * avg_c, deg_map.get(c, 0))
                        if obj > best_obj:
                            best_obj = obj
                            best_c = c
                    options = [best_c]
                else:
                    max_t3 = max(cnt3.values())
                    tol3 = max(1e-9, max_t3 * 1e-6)
                    options = [c for c in options if cnt3[c] >= max_t3 - tol3]

            # Tier 4: avg arrival
            if len(options) > 1:
                if len(options) > 50:
                    options = sorted(options, key=lambda c: deg_map.get(c, 0), reverse=True)[:50]
                avg_arr = {}
                for c in options:
                    c_dists = _bfs(adj, c, max_cutoff)
                    arrivals = [min(c_dists.get(v, float('inf')), D_T.get(v, float('inf')))
                                for v in vuln_list if v in dm_finite]
                    valid = [a for a in arrivals if a < float('inf')]
                    avg_arr[c] = np.mean(valid) if valid else float('inf')
                min_avg = min(avg_arr.values())
                options = [c for c in options if avg_arr[c] <= min_avg + 1e-9]

            best_c = max(options, key=lambda c: deg_map.get(c, 0))

        T.append(best_c)
        candidates.discard(best_c)
        c_dists = _bfs(adj, best_c, max_cutoff)
        for v in vuln_list:
            d = c_dists.get(v, float('inf'))
            if d < D_T.get(v, float('inf')):
                D_T[v] = d

    return T


def load_algo(name):
    path = os.path.join(r'e:\btp\algos', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name + '_v5btest', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds


nets = load_networks()
protect_fn = load_algo('protect')

tests = [
    ('ca-GrQc',           'Highest_Degree', 'MCICM_HighP', 0.1, 0.3),
    ('ca-GrQc',           'Minority',       'COICM',       0.1, 0.1),
    ('facebook_combined', 'Highest_Degree', 'COICM',       0.1, 0.1),
    ('facebook_combined', 'Minority',       'MCICM_HighP', 0.1, 0.3),
]

for net_name, place_mode, model_name, pM, pT in tests:
    G = nets[net_name]
    if not nx.get_node_attributes(G, 'group'):
        rng = np.random.RandomState(42)
        assigns = rng.choice([0, 1], size=G.number_of_nodes(), p=[0.8, 0.2])
        for i, v in enumerate(G.nodes()):
            G.nodes[v]['group'] = int(assigns[i])
    csr = GraphCSR(G)
    est_fn = make_est_fn(csr)
    M_set, _, _ = place_m(G, mode=place_mode, seed=42)
    M = list(M_set)
    D_full, D_M, vuln = preprocess(G, M, full_apsp=True)
    common = dict(pM=pM, pT=pT, model='COICM', R=30, epsilon=0.05,
                  estimate_sp=est_fn, D_M=D_M, vulnerable_set=vuln, groups=[0,1])

    T_p  = protect_fn(G, M, 25, D=D_full, **common)
    T_b  = argus_v5_variant(G, M, 25, mode='balanced_t3', **common)
    T_c  = argus_v5_variant(G, M, 25, mode='cvar_lookahead', **common)

    print(f"\n=== {net_name}__{model_name}__{place_mode} ===")
    for k in [5, 10, 15, 20, 25]:
        def mm_of(T):
            r = estimate_sp_engine(csr, set(M), set(T[:k]), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
            return min(float(r[csr.node_to_idx[v]]) for v in vuln)
        mp, mb, mc = mm_of(T_p), mm_of(T_b), mm_of(T_c)
        print(f"  k={k:2d}: P={mp:.4f} | bal_T3={mb:.4f}({mb-mp:+.4f}) | cvar={mc:.4f}({mc-mp:+.4f})")
