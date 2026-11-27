"""
protect_v1a.py -- PROTECT + Optimization A: Vectorized Tiebreaks

Uses a precomputed boolean reach matrix (from D dict) so all 4 tiebreak tiers
run as NumPy column-slice sums instead of Python dict loops.
Requires D precomputed (APSP). Saves ~10-50x on tiebreak cost.
"""
import random
import numpy as np


def get_seeds(G, M, budget, **kwargs):
    pM       = kwargs.get('pM', 0.1)
    pT       = kwargs.get('pT', 0.1)
    R        = kwargs.get('R', 10)
    epsilon  = kwargs.get('epsilon', 0.05)
    estimate_sp = kwargs.get('estimate_sp')
    D        = kwargs.get('D', {})
    D_M      = kwargs.get('D_M', {})
    vulnerable_set = kwargs.get('vulnerable_set', set())
    model    = kwargs.get('model', 'COICM')

    vuln_list  = list(vulnerable_set)
    n_vuln     = len(vuln_list)
    if n_vuln == 0:
        return []

    D_M_arr    = np.array([D_M.get(v, float('inf')) for v in vuln_list])

    cands_list = list(set(G.nodes()) - set(M))
    n_cand     = len(cands_list)

    # ── Build reach matrix once ───────────────────────────────────────────────
    # reach[i, j] = True  iff  dist(cands_list[i], vuln_list[j]) <= D_M[vuln_j]
    reach = np.zeros((n_cand, n_vuln), dtype=bool)
    for i, c in enumerate(cands_list):
        d_row = D.get(c, {})
        for j, v in enumerate(vuln_list):
            reach[i, j] = d_row.get(v, float('inf')) <= D_M_arr[j]

    # D_T: closest seed so far to each vulnerable node
    D_T_arr = np.full(n_vuln, float('inf'))
    blocked = np.zeros(n_cand, dtype=bool)
    T = []

    for _ in range(budget):
        sp = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=R)
        if not vulnerable_set:
            break

        sp_arr  = np.array([sp[v] for v in vuln_list])
        min_sp  = float(sp_arr.min())
        active  = ~blocked
        if not active.any():
            break

        # ── Tier 1: cover the worst nodes ────────────────────────────────────
        worst_mask = sp_arr == min_sp
        cnt1       = reach[:, worst_mask].sum(axis=1).astype(float)
        cnt1[blocked] = -1.0
        max1       = float(cnt1[active].max())
        opts       = active & (cnt1 == max1)

        # ── Tier 2: epsilon window ────────────────────────────────────────────
        if opts.sum() > 1 and max1 == float(worst_mask.sum()):
            nw_mask = sp_arr <= min_sp + epsilon
            cnt2    = reach[:, nw_mask].sum(axis=1).astype(float)
            cnt2[~opts] = -1.0
            max2    = float(cnt2[opts].max())
            opts    = opts & (cnt2 == max2)

        # ── Tier 3: total coverage (candidate ∪ already-chosen seeds) ─────────
        if opts.sum() > 1:
            t_covers  = D_T_arr <= D_M_arr          # shape (n_vuln,)
            oi        = np.where(opts)[0]
            combined  = reach[oi, :] | t_covers     # broadcast (n_opts, n_vuln)
            cnt3      = combined.sum(axis=1)
            best_local = oi[cnt3 == cnt3.max()]
            opts = np.zeros(n_cand, dtype=bool)
            opts[best_local] = True

        # ── Tier 4: average D_T arrival ───────────────────────────────────────
        if opts.sum() > 1:
            oi = np.where(opts)[0]
            avg_arr = []
            for idx in oi:
                c = cands_list[idx]
                d_row  = D.get(c, {})
                D_Tc   = np.minimum(
                    np.array([d_row.get(v, float('inf')) for v in vuln_list]),
                    D_T_arr
                )
                valid  = D_Tc < float('inf')
                avg_arr.append(float(D_Tc[valid].mean()) if valid.any() else float('inf'))
            min_avg    = min(avg_arr)
            best_local = oi[np.array(avg_arr) == min_avg]
            opts = np.zeros(n_cand, dtype=bool)
            opts[best_local] = True

        chosen_idx = int(np.where(opts)[0][0]) if opts.any() else int(np.where(active)[0][0])
        t = cands_list[chosen_idx]
        T.append(t)
        blocked[chosen_idx] = True

        # Update D_T
        d_row = D.get(t, {})
        new_d = np.array([d_row.get(v, float('inf')) for v in vuln_list])
        D_T_arr = np.minimum(D_T_arr, new_d)

    return T
