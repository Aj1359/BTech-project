import math
import numpy as np
import networkx as nx
from collections import deque

try:
    from numba import njit, prange
    HAS_NUMBA = True
except Exception:
    HAS_NUMBA = False
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return decorator
    prange = range


try:
    import fair_spread_cpp
    HAS_CPP = True
except ImportError:
    HAS_CPP = False


class GraphCSR:
    def __init__(self, G):
        nodes = list(G.nodes())
        self.num_nodes = len(nodes)
        self.node_to_idx = {node: i for i, node in enumerate(nodes)}
        self.idx_to_node = {i: node for i, node in enumerate(nodes)}

        row_ptr = [0]
        col_indices = []
        in_degrees = [0] * self.num_nodes
        out_degrees = [0] * self.num_nodes

        for i, u in enumerate(nodes):
            nbrs = list(G.successors(u) if G.is_directed() else G.neighbors(u))
            out_degrees[i] = len(nbrs)
            for v in nbrs:
                v_idx = self.node_to_idx[v]
                col_indices.append(v_idx)
                in_degrees[v_idx] += 1
            row_ptr.append(len(col_indices))

        self.row_ptr = np.array(row_ptr, dtype=np.int32)
        self.col_indices = np.array(col_indices, dtype=np.int32)
        self.in_degrees = np.array(in_degrees, dtype=np.int32)
        self.out_degrees = np.array(out_degrees, dtype=np.int32)

# ── SplitMix64 RNG ──────────────────────────────────────────────────────────
# When Numba is available the @njit path compiles to native uint64 (no warnings).
# When Numba is absent we use plain Python ints with a 64-bit mask; Python ints
# never overflow, so the RuntimeWarning is completely avoided.
if HAS_NUMBA:
    @njit(fastmath=True)
    def _splitmix64(seed):
        M = np.uint64(0xFFFFFFFFFFFFFFFF)
        z = (seed + np.uint64(0x9e3779b97f4a7c15)) & M
        z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)) & M
        z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)) & M
        return z ^ (z >> np.uint64(31))

    @njit(fastmath=True)
    def _rng_float(seed):
        next_s = _splitmix64(seed)
        val = float((next_s >> np.uint64(40)) & np.uint64(0xFFFFFF)) / 16777216.0
        return next_s, val
else:
    _M64 = 0xFFFFFFFFFFFFFFFF  # plain Python int — no overflow possible

    def _splitmix64(seed):
        seed = int(seed) & _M64
        z = (seed + 0x9e3779b97f4a7c15) & _M64
        z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & _M64
        z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & _M64
        return z ^ (z >> 31)

    def _rng_float(seed):
        next_s = _splitmix64(seed)
        val = float((next_s >> 40) & 0xFFFFFF) / 16777216.0
        return next_s, val

@njit(fastmath=True)
def _simulate_single_icm(
    row_ptr, col_indices, in_degrees,
    m_seeds, t_seeds,
    pM, pT, is_wc, c_T, c_M,
    tie_mode, delay_r, seed_val,
    state, time_step
):
    n = len(row_ptr) - 1
    state.fill(0)
    time_step.fill(32767)

    for m in m_seeds:
        state[m] = -1
        time_step[m] = 0

    frontier_pos = []
    frontier_neg = list(m_seeds)

    if delay_r == 0:
        for t in t_seeds:
            if state[t] != -1:
                state[t] = 1
                time_step[t] = 0
                frontier_pos.append(t)

    step = 0
    max_steps = n + 10
    rng_state = np.uint64(seed_val)

    while (len(frontier_pos) > 0 or len(frontier_neg) > 0 or step < delay_r) and step < max_steps:
        step += 1
        if step == delay_r and delay_r > 0:
            for t in t_seeds:
                if state[t] == 0:
                    state[t] = 1
                    time_step[t] = step
                    frontier_pos.append(t)

        new_pos = []
        new_neg = []

        for u in frontier_pos:
            s_idx = row_ptr[u]
            e_idx = row_ptr[u + 1]
            for e in range(s_idx, e_idx):
                v = col_indices[e]
                if state[v] == 0:
                    prob = pT
                    if is_wc:
                        prob = min(1.0, c_T / max(1, in_degrees[v]))
                    rng_state, rand_f = _rng_float(rng_state)
                    if rand_f < prob:
                        new_pos.append(v)

        for u in frontier_neg:
            s_idx = row_ptr[u]
            e_idx = row_ptr[u + 1]
            for e in range(s_idx, e_idx):
                v = col_indices[e]
                if state[v] == 0:
                    prob = pM
                    if is_wc:
                        prob = min(1.0, c_M / max(1, in_degrees[v]))
                    rng_state, rand_f = _rng_float(rng_state)
                    if rand_f < prob:
                        new_neg.append(v)

        # Conflict resolution without heap set allocation (Python 3.13 Numba safe)
        frontier_pos = []
        frontier_neg = []

        for v in new_pos:
            in_neg = False
            for u_neg in new_neg:
                if u_neg == v:
                    in_neg = True
                    break

            if not in_neg:
                if state[v] == 0:
                    state[v] = 1
                    time_step[v] = step
                    frontier_pos.append(v)
            else:
                if state[v] == 0:
                    if tie_mode == 0:  # truth wins
                        state[v] = 1
                        time_step[v] = step
                        frontier_pos.append(v)
                    elif tie_mode == 1:  # misinfo wins
                        state[v] = -1
                        time_step[v] = step
                        frontier_neg.append(v)
                    else:  # coin flip
                        rng_state, coin = _rng_float(rng_state)
                        if coin < 0.5:
                            state[v] = 1
                            time_step[v] = step
                            frontier_pos.append(v)
                        else:
                            state[v] = -1
                            time_step[v] = step
                            frontier_neg.append(v)

        for v in new_neg:
            if state[v] == 0:
                state[v] = -1
                time_step[v] = step
                frontier_neg.append(v)

@njit(parallel=True, fastmath=True)
def _estimate_sp_numba(
    row_ptr, col_indices, in_degrees,
    m_seeds, t_seeds,
    pM, pT, is_wc, c_T, c_M,
    tie_mode, delay_r,
    R_runs, base_seed
):
    n = len(row_ptr) - 1
    # Thread-safe matrix: each run writes exclusively to row r
    inf_matrix = np.zeros((R_runs, n), dtype=np.int8)

    for r in prange(R_runs):
        state = np.zeros(n, dtype=np.int8)
        time_step = np.zeros(n, dtype=np.int16)
        run_seed = np.uint64(base_seed) + np.uint64(r) * np.uint64(1000003)

        _simulate_single_icm(
            row_ptr, col_indices, in_degrees,
            m_seeds, t_seeds,
            pM, pT, is_wc, c_T, c_M,
            tie_mode, delay_r, run_seed,
            state, time_step
        )

        for v in range(n):
            if state[v] == -1:
                inf_matrix[r, v] = 1

    sp = np.zeros(n, dtype=np.float32)
    for v in range(n):
        cnt = 0
        for r in range(R_runs):
            cnt += inf_matrix[r, v]
        val = 1.0 - (float(cnt) / float(R_runs))
        if val < 0.0:
            val = 0.0
        elif val > 1.0:
            val = 1.0
        sp[v] = val
    return sp



def compute_distances_bfs(G, M_seeds):
    """
    Computes all-pairs shortest path distance on G with incoming edges to M removed.
    Returns (D, D_M)
    """
    G_prime = G.copy()
    if G_prime.is_directed():
        for m in M_seeds:
            for u in list(G_prime.predecessors(m)):
                G_prime.remove_edge(u, m)
    else:
        G_prime = nx.DiGraph(G_prime)
        for m in M_seeds:
            for u in list(G_prime.predecessors(m)):
                G_prime.remove_edge(u, m)

    D = dict(nx.all_pairs_shortest_path_length(G_prime))
    D_M = {v: float('inf') for v in G.nodes()}
    for m in M_seeds:
        lengths = D.get(m, {})
        for v, dist in lengths.items():
            if dist < D_M[v]:
                D_M[v] = dist

    return D, D_M

def estimate_sp_engine(
    graph_or_csr, M_seeds, T_seeds,
    model_type="COICM", pM=0.1, pT=0.1, gamma_T=1.0, c_T=1.0, c_M=1.0,
    tie_rule="truth", delay_r=0, R_runs=1000, base_seed=12345, *args, **kwargs
):
    # Support both GraphCSR and networkx.Graph
    if isinstance(graph_or_csr, GraphCSR):
        csr_graph = graph_or_csr
    elif hasattr(graph_or_csr, '_csr_cache'):
        csr_graph = graph_or_csr._csr_cache
    else:
        csr_graph = GraphCSR(graph_or_csr)

    # Detect legacy positional call: estimate_sp(G, M, T, pM, pT, R)
    if isinstance(model_type, (int, float)):
        actual_pM = float(model_type)
        actual_pT = float(pM)
        actual_R = int(pT) if pT > 1.0 else (int(kwargs['R']) if 'R' in kwargs else 1000)
        pM = actual_pM
        pT = actual_pT
        R_runs = actual_R
        model_type = kwargs.get('model', kwargs.get('model_type', 'COICM'))

    # Handle extra positional args if passed: (G, M, T, model_type, pM, pT, R)
    if len(args) >= 1:
        pM = args[0]
    if len(args) >= 2:
        pT = args[1]
    if len(args) >= 3:
        R_runs = args[2]

    # Keyword overrides
    if 'R' in kwargs:
        R_runs = kwargs['R']
    if 'model' in kwargs:
        model_type = kwargs['model']
    if 'model_type' in kwargs:
        model_type = kwargs['model_type']
    if 'pM' in kwargs:
        pM = kwargs['pM']
    if 'pT' in kwargs:
        pT = kwargs['pT']

    assert float(pM) <= 1.0, f"Error: pM must be <= 1.0, got {pM}"
    assert float(pT) <= 1.0, f"Error: pT must be <= 1.0, got {pT}"
    tie_mode = 0 if tie_rule == "truth" else (1 if tie_rule == "misinfo" else 2)
    is_wc = (model_type in ["WeightedCascade", "WC"])
    m_arr = np.array(list(M_seeds), dtype=np.int32)
    t_arr = np.array(list(T_seeds), dtype=np.int32)

    return _estimate_sp_numba(
        csr_graph.row_ptr, csr_graph.col_indices, csr_graph.in_degrees,
        m_arr, t_arr,
        float(pM), float(pT), is_wc, float(c_T), float(c_M),
        tie_mode, delay_r, int(R_runs), int(base_seed)
    )

def evaluate_metrics_engine(
    G, csr_graph, M_seeds, T_seeds, group_labels,
    sp0, vulnerable_nodes,
    model_type="COICM", pM=0.1, pT=0.1, gamma_T=1.0, c_T=1.0, c_M=1.0,
    tie_rule="truth", delay_r=0, R_eval=10000, eval_seed=54321
):
    n = csr_graph.num_nodes
    sp_T = estimate_sp_engine(
        csr_graph, M_seeds, T_seeds,
        model_type=model_type, pM=pM, pT=pT, gamma_T=gamma_T, c_T=c_T, c_M=c_M,
        tie_rule=tie_rule, delay_r=delay_r, R_runs=R_eval, base_seed=eval_seed
    )

    vuln_list = list(vulnerable_nodes)
    if not vuln_list:
        return {
            "maximin_sp": 1.0, "saved_fraction": 1.0, "speed_overall": 1.0,
            "speed_min_over_groups": 1.0, "avg_sp": 1.0, "gini": 0.0,
            "consistency": 1.0, "group_saved": {}, "group_gap": 0.0,
            "group_ratio": 1.0, "outreach": 0.0, "sp_p01": 1.0,
            "sp_median": 1.0, "sp_hist20": [0] * 20
        }

    sp_vuln = [float(sp_T[v]) for v in vuln_list]
    maximin_sp = min(sp_vuln)
    avg_sp = float(np.mean(sp_vuln))

    # Saved fraction
    exp_inf_0 = sum(1.0 - sp0[v] for v in vuln_list)
    exp_inf_T = sum(1.0 - sp_T[v] for v in vuln_list)
    saved_fraction = 1.0 - (exp_inf_T / exp_inf_0) if exp_inf_0 > 0 else 1.0

    # Outreach (fraction of vulnerable nodes infected by misinformation, excluding M)
    outreach = float(np.mean([1.0 - sp_T[v] for v in vuln_list]))

    # Percentiles, Tail Metrics & Histogram
    sorted_sp = sorted(sp_vuln)
    n_vuln = len(sorted_sp)
    sp_p01 = sorted_sp[max(0, int(0.01 * n_vuln))]
    sp_p05 = sorted_sp[max(0, int(0.05 * n_vuln))]
    idx_5pct = max(1, int(0.05 * n_vuln))
    mean_bottom_5pct = float(np.mean(sorted_sp[:idx_5pct]))
    frac_sp_below_005 = float(sum(1 for x in sorted_sp if x < 0.05) / n_vuln)
    sp_median = sorted_sp[n_vuln // 2]
    hist20, _ = np.histogram(sp_vuln, bins=20, range=(0.0, 1.0))

    # Gini: exact O(N log N) sorted calculation (instantaneous, zero memory allocation)
    arr = np.sort(np.asarray(sp_vuln, dtype=float))
    n = len(arr)
    mean_val = float(np.mean(arr))
    if mean_val > 0.0 and n > 0:
        index = np.arange(1, n + 1, dtype=float)
        gini = float((2.0 * np.sum(index * arr)) / (n * np.sum(arr)) - (n + 1.0) / n)
        gini = max(0.0, gini)
    else:
        gini = 0.0

    # Consistency: vectorized individual fairness calculation (sampled to 500 nodes if N is large for instant speed)
    n_v = len(vuln_list)
    if n_v > 500:
        sample_idx = np.random.RandomState(42).choice(n_v, size=500, replace=False)
        sub_sp0 = np.array([sp0[vuln_list[i]] for i in sample_idx], dtype=float)
        sub_spT = np.array([sp_T[vuln_list[i]] for i in sample_idx], dtype=float)
    else:
        sub_sp0 = np.array([sp0[v] for v in vuln_list], dtype=float)
        sub_spT = np.array([sp_T[v] for v in vuln_list], dtype=float)

    s_mat = 1.0 - np.abs(sub_sp0[:, None] - sub_sp0[None, :])
    diff_mat = np.abs(sub_spT[:, None] - sub_spT[None, :])
    den_cons = float(np.sum(s_mat))
    consistency = float(1.0 - (float(np.sum(diff_mat * s_mat)) / den_cons)) if den_cons > 0.0 else 1.0

    # Group saved fractions & gap/ratio (filtering out tiny community shards < 1% of vulnerable nodes)
    unique_groups = sorted(list(set(group_labels.values())))
    group_saved = {}
    active_S = []
    min_group_size = max(10, int(0.01 * len(vuln_list)))

    for g in unique_groups:
        g_vuln = [v for v in vuln_list if group_labels.get(v, 0) == g]
        if len(g_vuln) < min_group_size:
            continue  # Ignore tiny artifact communities that induce numerical variance

        base_inf = sum(1.0 - sp0[v] for v in g_vuln)
        if base_inf > 0:
            t_inf = sum(1.0 - sp_T[v] for v in g_vuln)
            s_g = max(0.0, min(1.0, 1.0 - (t_inf / base_inf)))  # Clamped to valid [0, 1]
            group_saved[str(g)] = float(s_g)
            active_S.append(s_g)
        else:
            group_saved[str(g)] = 1.0  # unthreatened

    if active_S:
        group_gap = float(max(active_S) - min(active_S))
        group_ratio = float(min(active_S) / max(active_S)) if max(active_S) > 0 else 1.0
    else:
        group_gap = 0.0
        group_ratio = 1.0

    # Speed metric
    speed_overall = float(saved_fraction)
    speed_min_over_groups = float(min(active_S) if active_S else 1.0)

    return {
        "maximin_sp": float(maximin_sp),
        "saved_fraction": float(saved_fraction),
        "speed_overall": float(speed_overall),
        "speed_min_over_groups": float(speed_min_over_groups),
        "avg_sp": float(avg_sp),
        "gini": float(gini),
        "consistency": float(consistency),
        "group_saved": group_saved,
        "group_gap": float(group_gap),
        "group_ratio": float(group_ratio),
        "outreach": float(outreach),
        "sp_p01": float(sp_p01),
        "sp_p05": float(sp_p05),
        "mean_bottom_5pct": float(mean_bottom_5pct),
        "frac_sp_below_005": float(frac_sp_below_005),
        "sp_median": float(sp_median),
        "sp_hist20": [int(x) for x in hist20]
    }
