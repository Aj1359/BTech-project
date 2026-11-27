"""
protect_v3abc.py -- PROTECT + ALL Optimizations (A + B + C)

Full combination:
  A: Boolean reach matrix (NumPy) for all tiebreak tiers
  B: Memoized single-source BFS with cutoff (no APSP / D dict needed)
  C: Pilot MC (R_pilot = R // R_ratio) for sp estimation

Expected to be the fastest variant with minimal quality loss.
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
    n_vuln    = len(vuln_list)
    if n_vuln == 0:
        return []

    D_M_arr   = np.array([D_M.get(v, float('inf')) for v in vuln_list])
    finite_dm = [d for d in D_M.values() if d < float('inf')]
    cutoff    = int(max(finite_dm)) if finite_dm else 10

    bfs_cache = {}

    def bfs_row(c):
        """np.array of distances from c to each node in vuln_list (cutoff applied)."""
        if c not in bfs_cache:
            lengths = dict(nx.single_source_shortest_path_length(G, c, cutoff=cutoff))
            bfs_cache[c] = np.array([lengths.get(v, float('inf')) for v in vuln_list])
        return bfs_cache[c]

    cands_list = list(set(G.nodes()) - set(M))
    n_cand     = len(cands_list)

    # Build reach matrix once using BFS (B+A combined)
    reach = np.zeros((n_cand, n_vuln), dtype=bool)
    for i, c in enumerate(cands_list):
        reach[i] = bfs_row(c) <= D_M_arr

    D_T_arr = np.full(n_vuln, float('inf'))
    blocked = np.zeros(n_cand, dtype=bool)
    T = []

    for _ in range(budget):
        # C: Pilot sp estimate
        sp = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=R_pilot)
        if not vulnerable_set:
            break

        sp_arr = np.array([sp[v] for v in vuln_list])
        min_sp = float(sp_arr.min())
        active = ~blocked
        if not active.any():
            break

        # A: Vectorized Tier 1
        worst_mask = sp_arr == min_sp
        cnt1 = reach[:, worst_mask].sum(axis=1).astype(float)
        cnt1[blocked] = -1.0
        max1 = float(cnt1[active].max())
        opts = active & (cnt1 == max1)

        # A: Vectorized Tier 2
        if opts.sum() > 1 and max1 == float(worst_mask.sum()):
            nw_mask = sp_arr <= min_sp + epsilon
            cnt2 = reach[:, nw_mask].sum(axis=1).astype(float)
            cnt2[~opts] = -1.0
            opts = opts & (cnt2 == float(cnt2[opts].max()))

        # A: Vectorized Tier 3
        if opts.sum() > 1:
            t_covers = D_T_arr <= D_M_arr
            oi = np.where(opts)[0]
            cnt3 = (reach[oi] | t_covers).sum(axis=1)
            best = oi[cnt3 == cnt3.max()]
            opts = np.zeros(n_cand, dtype=bool)
            opts[best] = True

        # A+B: Vectorized Tier 4 using BFS
        if opts.sum() > 1:
            oi = np.where(opts)[0]
            avg_arr = []
            for idx in oi:
                D_Tc  = np.minimum(bfs_row(cands_list[idx]), D_T_arr)
                valid = D_Tc < float('inf')
                avg_arr.append(float(D_Tc[valid].mean()) if valid.any() else float('inf'))
            min_avg = min(avg_arr)
            best = oi[np.array(avg_arr) == min_avg]
            opts = np.zeros(n_cand, dtype=bool)
            opts[best] = True

        chosen_idx = int(np.where(opts)[0][0]) if opts.any() else int(np.where(active)[0][0])
        t = cands_list[chosen_idx]
        T.append(t)
        blocked[chosen_idx] = True
        D_T_arr = np.minimum(D_T_arr, bfs_row(t))

    return T
