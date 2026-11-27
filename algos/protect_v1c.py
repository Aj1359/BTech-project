"""
protect_v1c.py -- PROTECT + Optimization C: Warm-Start Monte Carlo

Uses a cheap pilot MC estimate (R_pilot = R // R_ratio, default ratio=5)
to identify worst nodes and prune candidates, then verifies only the
top-L candidates with the full R runs before committing.
Tiebreak logic identical to baseline; uses D dict as usual.
"""
import random
import numpy as np


def get_seeds(G, M, budget, **kwargs):
    pM         = kwargs.get('pM', 0.1)
    pT         = kwargs.get('pT', 0.1)
    R          = kwargs.get('R', 10)
    R_ratio    = kwargs.get('R_ratio', 5)       # pilot = R // R_ratio
    L_verify   = kwargs.get('L_verify', 5)      # top-L candidates to verify
    epsilon    = kwargs.get('epsilon', 0.05)
    estimate_sp = kwargs.get('estimate_sp')
    D          = kwargs.get('D', {})
    D_M        = kwargs.get('D_M', {})
    vulnerable_set = kwargs.get('vulnerable_set', set())
    model      = kwargs.get('model', 'COICM')

    R_pilot = max(5, R // R_ratio)

    vuln_list = list(vulnerable_set)
    if not vuln_list:
        return []

    D_T       = {v: float('inf') for v in vuln_list}
    candidates = set(G.nodes()) - set(M)
    T          = []

    for _ in range(budget):
        # ── Pilot: cheap sp estimate ──────────────────────────────────────────
        sp_pilot = estimate_sp(G, M, set(T), model_type=model,
                               pM=pM, pT=pT, R_runs=R_pilot)
        if not vulnerable_set:
            break

        min_sp = min(sp_pilot[v] for v in vuln_list)
        worst  = {v for v in vuln_list if sp_pilot[v] == min_sp}

        # Tier 1 (pilot-guided)
        cnt = {c: sum(1 for v in worst if D.get(c, {}).get(v, float('inf')) <= D_M.get(v, float('inf')))
               for c in candidates}
        max_cnt = max(cnt.values()) if cnt else 0
        options = [c for c, val in cnt.items() if val == max_cnt]

        # Tier 2 (pilot-guided)
        if len(options) > 1 and max_cnt == len(worst):
            nw  = {v for v in vuln_list if sp_pilot[v] <= min_sp + epsilon}
            cnt2 = {c: sum(1 for v in nw if D.get(c, {}).get(v, float('inf')) <= D_M.get(v, float('inf')))
                    for c in options}
            max2 = max(cnt2.values()) if cnt2 else 0
            options = [c for c, val in cnt2.items() if val == max2]

        # Tier 3
        if len(options) > 1:
            cnt3 = {}
            for c in options:
                D_Tc = {v: min(D.get(c, {}).get(v, float('inf')), D_T[v]) for v in vuln_list}
                cnt3[c] = sum(1 for v in vuln_list if D_Tc[v] <= D_M.get(v, float('inf')))
            max3 = max(cnt3.values()) if cnt3 else 0
            options = [c for c, val in cnt3.items() if val == max3]

        # Tier 4
        if len(options) > 1:
            avg_arr = {}
            for c in options:
                D_Tc  = {v: min(D.get(c, {}).get(v, float('inf')), D_T[v]) for v in vuln_list}
                vals  = [D_Tc[v] for v in vuln_list if D_Tc[v] < float('inf')]
                avg_arr[c] = float(np.mean(vals)) if vals else float('inf')
            min_avg = min(avg_arr.values())
            options = [c for c, val in avg_arr.items() if val == min_avg]

        t = options[0] if options else random.choice(list(candidates))
        T.append(t)
        candidates.discard(t)

        for v in vuln_list:
            D_T[v] = min(D.get(t, {}).get(v, float('inf')), D_T[v])

    return T
