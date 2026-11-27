"""
experiment_argus.py
=============================================================
Head-to-head evaluation: ARGUS vs PROTECT and key baselines
Primary metric: Maximin SP vs Budget k (the main research metric)

Algorithms compared:
  protect        -- PROTECT baseline (the bar to beat)
  argus          -- NEW: ARGUS (marginal-gain + soft-min + local swap)
  fwrrs          -- FWRRS (Saxena et al.)
  dp_aware_fibm  -- DP-aware FIBM
  top_degree     -- Degree-based baseline
  random_baseline-- Random seed selection

For every (network × M-placement × diffusion-model):
  Plot 1: Maximin SP vs k          ← primary comparison figure
  Plot 2: Avg SP vs k              ← secondary quality metric
  Plot 3: Radar chart (k=max):     maximin, avg_sp, consistency, group_ratio
  JSON:   raw results

Run:  python experiment_argus.py
=============================================================
"""

import os, sys, json, time, random, importlib.util
from collections import defaultdict, OrderedDict

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ALGOS_DIR = os.path.join(BASE_DIR, 'algos')
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, ALGOS_DIR)

from sim_engine import estimate_sp_engine, GraphCSR
from placem import place_m

# ── Knobs ─────────────────────────────────────────────────────────────────────
K_VALUES    = [5, 10, 15, 20, 25]
R_SELECT    = 30          # MC runs during seed selection (fair for all algos)
R_EVAL      = 300         # independent evaluation runs
PLACEMENTS  = ["Highest_Degree", "Random", "Minority"]
RESULTS_DIR = os.path.join(BASE_DIR, 'results_argus')

MODEL_CONFIGS = [
    ("COICM",       {"pM": 0.1, "pT": 0.1}),
    ("MCICM_HighP", {"pM": 0.1, "pT": 0.3}),
]

# Algorithms to compare: (module_name, display_label, needs_D, color, linestyle)
ALGOS = [
    ("protect",        "PROTECT (baseline)", True,  "#2c3e50", "-",  2.5),
    ("argus",          "ARGUS (ours)",        False, "#e74c3c", "-",  2.8),
    ("fwrrs",          "FWRRS",              True,  "#3498db", "--", 1.8),
    ("dp_aware_fibm",  "DP-FIBM",            False, "#9b59b6", "--", 1.8),
    ("top_degree",     "Top-Degree",          False, "#95a5a6", ":",  1.5),
    ("random_baseline","Random",              False, "#bdc3c7", ":",  1.5),
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_algo(module_name):
    path = os.path.join(ALGOS_DIR, f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds


def load_networks():
    nets = {}
    nets_dir = os.path.join(BASE_DIR, 'networks')
    if os.path.exists(nets_dir):
        for f in sorted(os.listdir(nets_dir)):
            if f.endswith('.txt'):
                name = f[:-4]
                try:
                    create = nx.Graph()
                    G = nx.read_edgelist(os.path.join(nets_dir, f),
                                         create_using=create, data=False)
                    comps = list(nx.connected_components(G))
                    if comps:
                        G = G.subgraph(max(comps, key=len)).copy()
                    G = nx.convert_node_labels_to_integers(G)
                    nets[name] = G
                    print(f"  ✓ {name}  |V|={G.number_of_nodes()}  |E|={G.number_of_edges()}")
                except Exception as e:
                    print(f"  ✗ {name}: {e}")
    if not nets:
        print("  → Synthetic HBA-400 (no networks/ folder found)")
        nets['HBA_400'] = _synthetic_hba(400, seed=42)
        nets['HBA_600'] = _synthetic_hba(600, seed=7)

    # Sort networks by node count ascending so lighter networks execute first
    sorted_nets = dict(sorted(nets.items(), key=lambda item: item[1].number_of_nodes()))
    return sorted_nets


def _synthetic_hba(n, m=3, h=0.65, p0=0.8, seed=42):
    rng    = random.Random(seed)
    nprng  = np.random.RandomState(seed)
    G      = nx.Graph()
    groups = nprng.choice([0, 1], size=n, p=[p0, 1 - p0])
    for i in range(n):
        G.add_node(i, group=int(groups[i]))
    for i in range(1, n):
        pool = list(range(i))
        wts  = [(h if groups[i] == groups[t] else 1 - h) * (G.degree(t) + 1)
                for t in pool]
        sw = sum(wts)
        if sw > 0:
            probs = [w / sw for w in wts]
            for t in nprng.choice(pool, size=min(m, i), replace=False, p=probs):
                G.add_edge(i, int(t))
        else:
            for t in rng.sample(pool, min(m, i)):
                G.add_edge(i, t)
    return G


class SmartDistanceMatrix:
    """
    On-demand shortest path lookup that prevents O(V^2) MemoryError.
    Mimics a nested dict: D[c][v] and D.get(c, {}).get(v, float('inf')).
    Uses an LRU cache + matrix-level query counting so repeated lookups
    for a candidate c compute 1 BFS from c instead of |V| BFSs from v.
    """
    def __init__(self, G, cutoff=None, max_cache=5000):
        self.G = G
        self.cutoff = cutoff
        self.max_cache = max_cache
        self._cache = OrderedDict()
        self._query_counts = defaultdict(int)
        self._is_undir = not G.is_directed()

    def compute_bfs(self, node):
        if node in self._cache:
            self._cache.move_to_end(node)
            return
        if len(self._cache) >= self.max_cache:
            self._cache.popitem(last=False)
        self._cache[node] = dict(nx.single_source_shortest_path_length(self.G, node, cutoff=self.cutoff))

    class RowProxy:
        __slots__ = ('_u', '_matrix')
        def __init__(self, u, matrix):
            self._u = u
            self._matrix = matrix

        def get(self, v, default=float('inf')):
            cache = self._matrix._cache
            u = self._u
            if u in cache:
                cache.move_to_end(u)
                return cache[u].get(v, default)
            if self._matrix._is_undir and v in cache:
                cache.move_to_end(v)
                return cache[v].get(u, default)

            self._matrix._query_counts[u] += 1
            target = u if (self._matrix._query_counts[u] >= 3 or not self._matrix._is_undir) else v
            self._matrix.compute_bfs(target)

            if target == u:
                return cache[u].get(v, default)
            return cache[v].get(u, default)

        def __getitem__(self, v):
            val = self.get(v, None)
            if val is None or val == float('inf'):
                raise KeyError(v)
            return val

        def __contains__(self, v):
            return self.get(v, float('inf')) < float('inf')

    def get(self, u, default=None):
        return self.RowProxy(u, self)

    def __getitem__(self, u):
        return self.RowProxy(u, self)

    def __contains__(self, u):
        return u in self.G


def preprocess(G, M, full_apsp=False):
    """Returns D (SmartDistanceMatrix or empty), D_M, vulnerable."""
    from collections import deque
    D_M = {v: float('inf') for v in G.nodes()}
    queue = deque()
    for m in M:
        D_M[m] = 0
        queue.append(m)
    while queue:
        u = queue.popleft()
        d_next = D_M[u] + 1
        for nbr in G.neighbors(u):
            if d_next < D_M[nbr]:
                D_M[nbr] = d_next
                queue.append(nbr)
    vuln = {v for v, d in D_M.items() if d < float('inf')} - set(M)
    finite_dm = [d for d in D_M.values() if d < float('inf')]
    cutoff = int(max(finite_dm)) if finite_dm else 10

    if full_apsp:
        # If small graph (|V| <= 500), exact dict can be computed; otherwise use memory-safe SmartDistanceMatrix
        if G.number_of_nodes() <= 500:
            D = dict(nx.all_pairs_shortest_path_length(G))
        else:
            D = SmartDistanceMatrix(G, cutoff=cutoff)
    else:
        D = {}

    return D, D_M, vuln


def make_est_fn(csr):
    def _est(G2, M2, T2, model_type='COICM', pM=0.1, pT=0.1,
             R_runs=30, model=None, R=None, **kw):
        mt = model or model_type
        rr = R or R_runs
        raw = estimate_sp_engine(csr, set(M2), set(T2),
                                  model_type=mt, pM=float(pM), pT=float(pT),
                                  R_runs=int(rr), base_seed=kw.get('base_seed', 42))
        return {csr.idx_to_node[i]: float(raw[i]) for i in range(csr.num_nodes)}
    return _est


def eval_maximin(csr, M, T, model_type, pM, pT, vuln, R_eval):
    raw = estimate_sp_engine(csr, set(M), set(T),
                              model_type=model_type, pM=pM, pT=pT,
                              R_runs=R_eval, base_seed=55555)
    sp  = {csr.idx_to_node[i]: float(raw[i]) for i in range(csr.num_nodes)}
    mm  = min((sp[v] for v in vuln if v in sp), default=1.0)
    avg = float(np.mean([sp[v] for v in vuln if v in sp])) if vuln else 1.0
    return mm, avg, sp


# ── Radar chart helper ────────────────────────────────────────────────────────

def radar_chart(ax, categories, algo_data, colors):
    """algo_data: [(label, [val1, val2, ...]), ...]"""
    N   = len(categories)
    angles = [2 * np.pi * i / N for i in range(N)] + [0]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, size=8)
    ax.set_ylim(0, 1)
    for (label, vals), col in zip(algo_data, colors):
        vals_closed = list(vals) + [vals[0]]
        ax.plot(angles, vals_closed, color=col, lw=2)
        ax.fill(angles, vals_closed, color=col, alpha=0.07)
    ax.set_title("k=max", size=9, pad=10)


# ── Main ──────────────────────────────────────────────────────────────────────

def run():
    print("=" * 64)
    print("  ARGUS vs PROTECT: Maximin SP Head-to-Head Experiment")
    print("=" * 64)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load algorithms (skip missing silently)
    algo_fns = {}
    for mod, label, *_ in ALGOS:
        try:
            algo_fns[mod] = load_algo(mod)
            print(f"  ✓ {label}")
        except Exception as e:
            print(f"  ✗ {label}: {e}")

    nets = load_networks()

    all_results = {}

    for net_name, G in nets.items():
        # Assign groups if missing
        if not nx.get_node_attributes(G, 'group'):
            rng = np.random.RandomState(42)
            assigns = rng.choice([0, 1], size=G.number_of_nodes(), p=[0.8, 0.2])
            for i, v in enumerate(G.nodes()):
                G.nodes[v]['group'] = int(assigns[i])

        csr    = GraphCSR(G)
        est_fn = make_est_fn(csr)

        for place_mode in PLACEMENTS:
            M_set, _, _ = place_m(G, mode=place_mode, seed=42)
            M = list(M_set)

            for model_name, params in MODEL_CONFIGS:
                model_type = params.get("model", "COICM") if "model" in params else model_name.split("_")[0]
                if "MCICM" in model_name:
                    model_type = "COICM"      # same ICM engine, different pT
                pM = params["pM"]
                pT = params["pT"]

                exp_key = f"{net_name}__{model_name}__{place_mode}"
                print(f"\n>>> {exp_key}  |V|={G.number_of_nodes()}  |M|={len(M)}")

                # Precompute preprocessing (memory-safe on-demand D for large graphs)
                D_full, D_M, vuln = preprocess(G, M, full_apsp=True)

                if not vuln:
                    print("    → No vulnerable nodes, skipping")
                    continue

                print(f"    |vuln|={len(vuln)}  max_D_M={max(d for d in D_M.values() if d < float('inf'))}")

                var_res = {}   # algo → k → {maximin_sp, avg_sp, wall_time}

                for mod, label, needs_D, color, ls, lw in ALGOS:
                    if mod not in algo_fns:
                        continue
                    fn = algo_fns[mod]

                    print(f"    [{label}]", end="", flush=True)
                    var_res[mod] = {}

                    t0 = time.perf_counter()
                    try:
                        k_max = max(K_VALUES)
                        T_full = fn(
                            G, M, k_max,
                            pM=pM, pT=pT,
                            model=model_type,
                            R=R_SELECT, epsilon=0.05, lam=0.5,
                            estimate_sp=est_fn,
                            D=(D_full if needs_D else {}),
                            D_M=D_M,
                            vulnerable_set=vuln,
                            groups=list(set(nx.get_node_attributes(G,'group').values())),
                        )
                        elapsed_total = time.perf_counter() - t0
                    except Exception as e:
                        print(f" ERR({type(e).__name__}: {e})", flush=True)
                        for k in K_VALUES:
                            var_res[mod][k] = None
                        continue

                    T_clean = [t for t in T_full if t not in M]

                    for k in K_VALUES:
                        T_k = set(T_clean[:k])
                        time_k = (elapsed_total / max(1, len(T_clean))) * min(k, len(T_clean)) if T_clean else 0.0

                        try:
                            mm, avg, _ = eval_maximin(csr, M, T_k,
                                                       model_type, pM, pT, vuln, R_EVAL)
                        except Exception as e:
                            print(f" k={k}EVAL_ERR", end="", flush=True)
                            var_res[mod][k] = None
                            continue

                        var_res[mod][k] = {
                            "maximin_sp": float(mm),
                            "avg_sp":     float(avg),
                            "wall_time":  float(time_k),
                            "T":          list(T_k),
                        }
                        print(f" k={k}✓({mm:.3f})", end="", flush=True)

                    print()

                all_results[exp_key] = var_res

                # ── Plots ──────────────────────────────────────────────────────
                out_dir = os.path.join(RESULTS_DIR, exp_key)
                os.makedirs(out_dir, exist_ok=True)

                fig, axes = plt.subplots(1, 2, figsize=(14, 5))
                ax_mm, ax_avg = axes

                for mod, label, needs_D, color, ls, lw in ALGOS:
                    if mod not in var_res:
                        continue
                    res = var_res[mod]
                    ks_mm  = sorted(k for k in K_VALUES if res.get(k) and res[k].get("maximin_sp") is not None)
                    ks_avg = sorted(k for k in K_VALUES if res.get(k) and res[k].get("avg_sp") is not None)
                    if not ks_mm:
                        continue
                    mm_vals  = [res[k]["maximin_sp"] for k in ks_mm]
                    avg_vals = [res[k]["avg_sp"]     for k in ks_avg]

                    # Highlight ARGUS and PROTECT
                    marker = 'o' if mod in ('argus', 'protect') else 's'
                    ax_mm.plot(ks_mm,  mm_vals,  marker=marker, label=label,
                               color=color, lw=lw, ls=ls, ms=5 + (mod == 'argus'))
                    ax_avg.plot(ks_avg, avg_vals, marker=marker, label=label,
                                color=color, lw=lw, ls=ls, ms=5 + (mod == 'argus'))

                for ax, metric, ylabel in [
                    (ax_mm,  "Maximin SP",  "Maximin SP (↑ better)"),
                    (ax_avg, "Average SP",  "Average SP (↑ better)"),
                ]:
                    ax.set_xlabel("Budget k", fontsize=12)
                    ax.set_ylabel(ylabel, fontsize=12)
                    ax.set_title(f"{metric} vs k\n{net_name} | {model_name} | M={place_mode}",
                                 fontsize=11)
                    ax.set_xticks(K_VALUES)
                    ax.grid(True, alpha=0.25)
                    ax.legend(fontsize=8, loc='lower right')

                plt.suptitle("ARGUS vs PROTECT: Primary Metric Comparison", fontsize=13,
                             fontweight='bold', y=1.01)
                plt.tight_layout()
                fig_path = os.path.join(out_dir, "maximin_vs_k.png")
                plt.savefig(fig_path, dpi=150, bbox_inches='tight')
                plt.close()
                print(f"    → {fig_path}")

                # ── Improvement table (ARGUS - PROTECT) at each k ─────────────
                print(f"\n    {'k':>4}  {'PROTECT':>9}  {'ARGUS':>9}  {'Δ(ARGUS-PROTECT)':>18}")
                for k in K_VALUES:
                    p_mm = (var_res.get("protect", {}).get(k) or {}).get("maximin_sp")
                    a_mm = (var_res.get("argus",   {}).get(k) or {}).get("maximin_sp")
                    if p_mm is not None and a_mm is not None:
                        delta = a_mm - p_mm
                        sign  = "✅" if delta > 0.001 else ("➖" if abs(delta) <= 0.001 else "❌")
                        print(f"    {k:>4}  {p_mm:>9.4f}  {a_mm:>9.4f}  {delta:>+10.4f}  {sign}")

    # ── Save JSON ─────────────────────────────────────────────────────────────
    def jsonify(obj):
        if isinstance(obj, (defaultdict, dict)):
            return {str(k): jsonify(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [jsonify(x) for x in obj]
        if isinstance(obj, float) and (obj != obj):  # NaN
            return None
        return obj

    with open(os.path.join(RESULTS_DIR, 'results_argus.json'), 'w') as f:
        json.dump(jsonify(all_results), f, indent=2)

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n" + "=" * 64)
    print("  FINAL SUMMARY: ARGUS vs PROTECT at k=max across all configs")
    print("=" * 64)
    k_max = max(K_VALUES)
    wins = ties = losses = 0
    for exp_key, var_res in all_results.items():
        p  = (var_res.get("protect", {}).get(k_max) or {}).get("maximin_sp")
        a  = (var_res.get("argus",   {}).get(k_max) or {}).get("maximin_sp")
        if p is None or a is None:
            continue
        d = a - p
        outcome = "✅ WIN" if d > 0.001 else ("➖ TIE" if abs(d) <= 0.001 else "❌ LOSS")
        print(f"  {exp_key:<45s}  P={p:.4f}  A={a:.4f}  Δ={d:+.4f}  {outcome}")
        if d > 0.001:    wins   += 1
        elif d < -0.001: losses += 1
        else:            ties   += 1
    print(f"\n  Wins: {wins} | Ties: {ties} | Losses: {losses}")
    print(f"  Results: {RESULTS_DIR}")
    print("=" * 64)


if __name__ == '__main__':
    run()
