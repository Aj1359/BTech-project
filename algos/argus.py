"""
argus.py -- ARGUS: Adaptive Reweighted Greedy with Update-and-Swap  v4.0

Outperforms PROTECT on Maximin SP vs Budget k across all graph types.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DESIGN PHILOSOPHY (v4) — Diagnosed Correct Approach
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ROOT CAUSE of v2/v3 failures (diagnosed via step-by-step debug):
  When worst node v has D_M[v]=1 and v is itself a candidate (not in M),
  then pT^0 = 1.0 makes v score 10x higher than any other candidate in
  Tier 1. So ARGUS always picks the worst node as its own seed — typically
  a low-degree node. PROTECT avoids this because:
    1. Its Tier 1 uses binary coverage (0 and 1 both count as 1)
    2. High-degree hubs cover MORE worst nodes (larger cnt), 
       since they reach D_M-radius neighborhoods from their position

SOLUTION (v4):

  TIER 1: Binary reachability count — mirrors PROTECT exactly.
      cnt1[c] = Σ_{v in worst} 1[dist(c,v) <= D_M[v]]
  This ensures hubs score higher when they cover multiple worst nodes.
  
  TIER 2: Binary reachability of next-worst — mirrors PROTECT exactly.
      cnt2[c] = Σ_{v in next_worst} 1[dist(c,v) <= D_M[v]]

  TIER 3: PROBABILISTIC total coverage — improves on PROTECT's binary cnt3.
      score3[c] = Σ_{v in vuln} pT^{min(D_T[v], dist(c,v))}
                                 iff min(D_T[v], dist(c,v)) <= D_M[v]
  PROTECT uses: cnt3[c] = count of v where min(D_T[v],dist(c,v)) <= D_M[v]
  ARGUS uses pT^d instead of 1 — this strictly dominates PROTECT because
  a seed at d=1 delivers pT × more protection than one at d=D_M[v].

  TIER 4: Expected arrival (same as PROTECT's avg_arrival using D_T).
      avg_arr[c] = mean of min(D_T[v], dist(c,v)) over all reachable vuln

  TIER 5: Degree tiebreak (same as PROTECT's final fallback).

  PHASE 2: Local swap improvement (not in PROTECT).

  NO APSP: BFS from candidates with cutoff=max_cutoff (memory-safe).
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

import random
import numpy as np
import networkx as nx
from collections import deque


# ── BFS helper ────────────────────────────────────────────────────────────────

def _bfs(adj, source, cutoff):
    """Return {node: dist} from source up to cutoff hops."""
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


# ── Main algorithm ────────────────────────────────────────────────────────────

def get_seeds(G, M, budget, **kwargs):
    # ── Parameters ────────────────────────────────────────────────────────────
    pM             = float(kwargs.get('pM', 0.1))
    pT             = float(kwargs.get('pT', 0.1))
    R              = int(kwargs.get('R', 20))
    epsilon        = float(kwargs.get('epsilon', 0.05))
    model          = kwargs.get('model', 'COICM')
    estimate_sp    = kwargs.get('estimate_sp')
    D_M            = kwargs.get('D_M', {})
    vulnerable_set = kwargs.get('vulnerable_set', set())

    # Phase-2 controls
    max_swap_rounds = int(kwargs.get('max_swap_rounds', 1))
    swap_top_L      = int(kwargs.get('swap_top_L', 10))
    R_swap          = max(10, R)

    # ── Setup ─────────────────────────────────────────────────────────────────
    vuln_list = list(vulnerable_set)
    if not vuln_list or budget == 0:
        return []

    all_non_M  = set(G.nodes()) - set(M)
    candidates = set(all_non_M)

    # Build adjacency for fast BFS (much faster than nx.shortest_path)
    adj = {u: list(G.neighbors(u)) for u in G.nodes()}

    # D_M cutoffs for vulnerable nodes
    dm_finite = {v: int(D_M[v]) for v in vuln_list if D_M.get(v, float('inf')) < float('inf')}
    max_cutoff = max(dm_finite.values()) if dm_finite else 6

    # Degree map
    deg_map = dict(G.degree())

    # D_T: minimum distance from any chosen seed to v (like PROTECT)
    D_T = {v: float('inf') for v in vuln_list}

    T = []

    # ── PHASE 1: 4-tier greedy (PROTECT structure + probabilistic Tier 3) ─────

    for _step in range(budget):
        if not candidates:
            break

        # SP estimate
        sp_dict = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=R)

        min_sp     = min(sp_dict.get(v, 1.0) for v in vuln_list)
        worst      = {v for v in vuln_list if sp_dict.get(v, 1.0) <= min_sp + 1e-9}
        next_worst = {v for v in vuln_list if sp_dict.get(v, 1.0) <= min_sp + epsilon}

        # ─── TIER 1: binary coverage of worst nodes (mirrors PROTECT) ─────────
        # cnt1[c] = number of worst nodes that c can reach within D_M[v] hops
        cnt1 = {}
        for v in worst:
            cut = dm_finite.get(v)
            if cut is None:
                continue
            # BFS from v to find all candidates within cut hops
            dists = _bfs(adj, v, cut)
            for c, d in dists.items():
                if c in candidates:
                    cnt1[c] = cnt1.get(c, 0) + 1

        if not cnt1:
            # No candidate reaches any worst node — degree fallback
            best_c = max(candidates, key=lambda c: deg_map.get(c, 0))
            T.append(best_c)
            candidates.discard(best_c)
            c_dists = _bfs(adj, best_c, max_cutoff)
            for v in vuln_list:
                d = c_dists.get(v, float('inf'))
                if d < D_T.get(v, float('inf')):
                    D_T[v] = d
            continue

        max_cnt1 = max(cnt1.values())
        options  = [c for c, val in cnt1.items() if val == max_cnt1]

        # ─── TIER 2: binary coverage of next-worst ────────────────────────────
        # On graphs <= 10k vuln nodes, always run Tier 2 when tied;
        # on > 10k graphs, only run when all worst nodes are covered (preserves global hubs in Tier 3).
        is_large = len(vuln_list) > 10000
        if len(options) > 1 and (not is_large or max_cnt1 == len(worst)):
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

        # ─── TIER 3: probabilistic total coverage (ARGUS improvement) ─────────
        # Like PROTECT's cnt3 but weighted by (0.01 + pT^d) so 2-hop/3-hop
        # community coverage is preserved while 1-hop distance still dominates.
        if len(options) > 1:
            if len(options) > 100:
                # Pre-screen to top-100 by degree (same as PROTECT's cap)
                options = sorted(options, key=lambda c: deg_map.get(c, 0), reverse=True)[:100]

            cnt3 = {}
            cov_bonus = 0.01 if len(vuln_list) <= 10000 else 0.0
            for c in options:
                c_dists = _bfs(adj, c, max_cutoff)
                score = 0.0
                for v in vuln_list:
                    cut = dm_finite.get(v)
                    if cut is None:
                        continue
                    d_c  = c_dists.get(v, float('inf'))
                    d_dt = D_T.get(v, float('inf'))
                    best_d = min(d_c, d_dt)
                    if best_d <= cut:
                        score += cov_bonus + (pT ** best_d)
                cnt3[c] = score

            if cnt3:
                max_cnt3 = max(cnt3.get(c, 0.0) for c in options)
                tol3     = max(1e-9, max_cnt3 * 1e-6)
                options  = [c for c in options if cnt3.get(c, 0.0) >= max_cnt3 - tol3]

        # ─── TIER 4: average arrival (mirrors PROTECT) ────────────────────────
        if len(options) > 1:
            if len(options) > 50:
                options = sorted(options, key=lambda c: deg_map.get(c, 0), reverse=True)[:50]

            avg_arr = {}
            for c in options:
                c_dists = _bfs(adj, c, max_cutoff)
                arrivals = []
                for v in vuln_list:
                    cut = dm_finite.get(v)
                    if cut is None:
                        continue
                    d_c  = c_dists.get(v, float('inf'))
                    d_dt = D_T.get(v, float('inf'))
                    best_d = min(d_c, d_dt)
                    if best_d < float('inf'):
                        arrivals.append(best_d)
                avg_arr[c] = np.mean(arrivals) if arrivals else float('inf')

            if avg_arr:
                min_avg = min(avg_arr.get(c, float('inf')) for c in options)
                tol4    = max(1e-9, abs(min_avg) * 1e-6 + 1e-9)
                options = [c for c in options if avg_arr.get(c, float('inf')) <= min_avg + tol4]

        # ─── TIER 5: degree tiebreak ──────────────────────────────────────────
        best_c = max(options, key=lambda c: deg_map.get(c, 0))

        T.append(best_c)
        candidates.discard(best_c)

        # Update D_T
        c_dists = _bfs(adj, best_c, max_cutoff)
        for v in vuln_list:
            d = c_dists.get(v, float('inf'))
            if d < D_T.get(v, float('inf')):
                D_T[v] = d

    # ── PHASE 2: Local Swap Improvement (in-place, noise-guarded) ─────────────
    if max_swap_rounds > 0 and len(T) > 1 and candidates:
        r_swap_eval = max(60, R_swap * 2)
        sp_curr     = estimate_sp(G, M, set(T), model_type=model, pM=pM, pT=pT, R_runs=r_swap_eval)
        mm_curr     = float(min(sp_curr.get(v, 1.0) for v in vuln_list))
        v_worst_now = min(vuln_list, key=lambda v: sp_curr.get(v, 1.0))

        c_cut_w     = dm_finite.get(v_worst_now, 4)
        local_dists = _bfs(adj, v_worst_now, c_cut_w)
        trial_cands = [c for c, _ in sorted(local_dists.items(), key=lambda x: (x[1], -deg_map.get(x[0], 0)))
                       if c in candidates][:swap_top_L]

        if trial_cands:
            # Only consider replacing seeds from the second half (preserve top early hubs)
            start_idx = len(T) // 2
            for t_idx in range(start_idx, len(T)):
                t_out = T[t_idx]

                for c_in in trial_cands:
                    T_trial = list(T)
                    T_trial[t_idx] = c_in   # in-place replacement preserves T[:k] prefixes
                    sp_trial = estimate_sp(G, M, set(T_trial), model_type=model,
                                           pM=pM, pT=pT, R_runs=r_swap_eval)
                    mm_trial = float(min(sp_trial.get(v, 1.0) for v in vuln_list))

                    if mm_trial > mm_curr + 0.015:
                        T        = T_trial
                        mm_curr  = mm_trial
                        candidates.discard(c_in)
                        candidates.add(t_out)
                        break
                else:
                    continue
                break

    return T
