"""
experiment_protect_speedup.py
=============================================================
Ablation experiment: PROTECT optimization combinations
  
Variants tested (combinatorial):
  v0        -- baseline (original protect.py)
  v1a       -- A: vectorized tiebreaks only
  v1b       -- B: lazy BFS only (no APSP)
  v1c       -- C: warm-start MC only
  v2ab      -- A+B
  v2ac      -- A+C
  v2bc      -- B+C
  v3abc     -- A+B+C (full combo)

For each (network, M-placement, model, variant, budget k):
  - Wall-clock time for seed selection (preprocessing included fairly)
  - Maximin SP evaluated with R_eval simulations

Outputs per (network, model, placement):
  - <net>_<model>_<place>_maximin_vs_k.png   (quality plot)
  - <net>_<model>_<place>_time_vs_k.png      (speed plot)
  - <net>_<model>_<place>_speedup_vs_k.png   (relative speedup vs v0)
  - results_speedup.json                      (all raw numbers)
=============================================================
"""

import os
import sys
import json
import time
import random
import importlib.util
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import defaultdict

# ── Path setup ────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
ALGOS_DIR = os.path.join(BASE_DIR, 'algos')
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, ALGOS_DIR)

from simulators import estimate_sp as sim_estimate_sp
from placem import place_m
from sim_engine import estimate_sp_engine, GraphCSR

# ── Experiment knobs ──────────────────────────────────────────────────────────
K_VALUES    = [5, 10, 15, 20, 25]
R_SELECT    = 20          # MC runs used DURING seed selection (kept same for all)
R_EVAL      = 200         # MC runs for final quality evaluation
R_RATIO     = 5           # C: pilot = R_SELECT // R_RATIO
EPSILON     = 0.05
RESULTS_DIR = os.path.join(BASE_DIR, 'results_speedup')

MODEL_CONFIGS = [
    ("COICM",      {"pM": 0.1, "pT": 0.1, "tie_rule": "truth", "delay": 0}),
    ("MCICM_HighP",{"pM": 0.1, "pT": 0.3, "tie_rule": "truth", "delay": 0}),
]

PLACEMENTS = ["Highest_Degree", "Random"]

# ── Variant registry ──────────────────────────────────────────────────────────
# (module_name, needs_apsp)
# needs_apsp = True  → preprocess() will compute full APSP; that time is charged
# needs_apsp = False → only D_M is computed (BFS from M sources); APSP skipped
VARIANTS = [
    ("protect",       True,  "v0: Baseline"),
    ("protect_v1a",   True,  "v1a: A (Vec)"),
    ("protect_v1b",   False, "v1b: B (LazyBFS)"),
    ("protect_v1c",   True,  "v1c: C (WarmMC)"),
    ("protect_v2ab",  False, "v2ab: A+B"),
    ("protect_v2ac",  True,  "v2ac: A+C"),
    ("protect_v2bc",  False, "v2bc: B+C"),
    ("protect_v3abc", False, "v3abc: A+B+C"),
]

# colour palette (8 variants)
COLORS = [
    "#2c3e50", "#e74c3c", "#3498db", "#2ecc71",
    "#9b59b6", "#f39c12", "#1abc9c", "#e67e22"
]

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_variant(module_name):
    path = os.path.join(ALGOS_DIR, f"{module_name}.py")
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds


def load_real_network(filepath, is_directed=False):
    create = nx.DiGraph() if is_directed else nx.Graph()
    G = nx.read_edgelist(filepath, create_using=create, data=False)
    comps = (list(nx.strongly_connected_components(G))
             if G.is_directed() else list(nx.connected_components(G)))
    if comps:
        G = G.subgraph(max(comps, key=len)).copy()
    G = nx.convert_node_labels_to_integers(G)
    return G


def generate_homophily_ba(n=400, m_attach=3, p_group0=0.8, h=0.6, seed=42):
    rng    = random.Random(seed)
    np_rng = np.random.RandomState(seed)
    G      = nx.Graph()
    groups = np_rng.choice([0, 1], size=n, p=[p_group0, 1 - p_group0])
    for i in range(n):
        G.add_node(i, group=int(groups[i]))
    for i in range(1, n):
        possible = list(range(i))
        wts = [(h if groups[i] == groups[t] else 1 - h) * (G.degree(t) + 1)
               for t in possible]
        sw = sum(wts)
        if sw > 0:
            probs = [w / sw for w in wts]
            for t in np_rng.choice(possible, size=min(m_attach, i), replace=False, p=probs):
                G.add_edge(i, int(t))
        else:
            for t in rng.sample(possible, min(m_attach, i)):
                G.add_edge(i, t)
    return G


def preprocess_full(G, M):
    """Full APSP preprocessing (D + D_M + vulnerable). Charged to variants that need it."""
    G_prime = G.copy()
    if G_prime.is_directed():
        for m in M:
            G_prime.remove_edges_from(list(G_prime.in_edges(m)))
    D_M = {v: float('inf') for v in G.nodes()}
    for m in M:
        for v, d in nx.single_source_shortest_path_length(G, m).items():
            if d < D_M[v]:
                D_M[v] = d
    vulnerable = {v for v, d in D_M.items() if d < float('inf')} - set(M)
    D = dict(nx.all_pairs_shortest_path_length(G))
    return D, D_M, vulnerable


def preprocess_light(G, M):
    """Light preprocessing: only D_M + vulnerable, NO APSP. For B/BC/AB/ABC variants."""
    D_M = {v: float('inf') for v in G.nodes()}
    for m in M:
        for v, d in nx.single_source_shortest_path_length(G, m).items():
            if d < D_M[v]:
                D_M[v] = d
    vulnerable = {v for v, d in D_M.items() if d < float('inf')} - set(M)
    return D_M, vulnerable


def wrap_estimate_sp(csr):
    """Returns an estimate_sp function backed by the fast sim_engine."""
    def _est(G_or_csr, M, T, model_type="COICM", pM=0.1, pT=0.1, R_runs=20, **kw):
        raw = estimate_sp_engine(
            csr, set(M), set(T),
            model_type=model_type, pM=float(pM), pT=float(pT),
            R_runs=int(R_runs), base_seed=kw.get('base_seed', 42)
        )
        return {csr.idx_to_node[i]: float(raw[i]) for i in range(csr.num_nodes)}
    return _est


def eval_maximin_sp(csr, M, T, model_type, pM, pT, R_eval):
    """Evaluates maximin SP over vulnerable nodes using the fast engine."""
    raw = estimate_sp_engine(
        csr, set(M), set(T),
        model_type=model_type, pM=float(pM), pT=float(pT),
        R_runs=R_eval, base_seed=99999
    )
    return raw   # indexed by node index; caller extracts min over vulnerable


# ── Main experiment ───────────────────────────────────────────────────────────

def run_experiment():
    print("=" * 62)
    print("  PROTECT Speedup Ablation Experiment")
    print("=" * 62)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load variant functions
    variant_fns = {}
    for mod_name, _, label in VARIANTS:
        try:
            variant_fns[mod_name] = load_variant(mod_name)
            print(f"  ✓ loaded {label}  ({mod_name})")
        except Exception as e:
            print(f"  ✗ FAILED to load {mod_name}: {e}")

    # Load networks
    networks = {}
    nets_dir = os.path.join(BASE_DIR, 'networks')
    if os.path.exists(nets_dir):
        for f in os.listdir(nets_dir):
            if f.endswith('.txt'):
                name = f[:-4]
                try:
                    G = load_real_network(os.path.join(nets_dir, f))
                    networks[name] = G
                    print(f"  ✓ network {name}  |V|={G.number_of_nodes()}  |E|={G.number_of_edges()}")
                except Exception as e:
                    print(f"  ✗ {name}: {e}")
    if not networks:
        print("  → No real networks; using synthetic Homophily-BA n=400")
        networks['HBA_400'] = generate_homophily_ba(n=400, seed=42)

    networks = dict(sorted(networks.items(), key=lambda item: item[1].number_of_nodes()))
    all_results = {}

    for net_name, G in networks.items():
        # Assign groups if missing
        if not nx.get_node_attributes(G, 'group'):
            rng = np.random.RandomState(42)
            assigns = rng.choice([0, 1], size=G.number_of_nodes(), p=[0.8, 0.2])
            for i, v in enumerate(G.nodes()):
                G.nodes[v]['group'] = int(assigns[i])

        csr = GraphCSR(G)

        for place_mode in PLACEMENTS:
            M_raw, _, _ = place_m(G, mode=place_mode, seed=42)
            M = list(M_raw)

            for model_name, params in MODEL_CONFIGS:
                model_type = params.get("model", "ICM")
                pM = params.get("pM", 0.1)
                pT = params.get("pT", 0.1)
                tie_rule = params.get("tie_rule", "truth")
                delay    = params.get("delay", 0)

                exp_key = f"{net_name}__{model_name}__{place_mode}"
                print(f"\n>>> {exp_key}")

                # Precompute once for APSP variants (charge time later per variant)
                D_full = None
                D_M_full = None
                vuln_full = None
                t_apsp = None
                if G.number_of_nodes() <= 5000:
                    try:
                        t0_apsp = time.perf_counter()
                        D_full, D_M_full, vuln_full = preprocess_full(G, M)
                        t_apsp = time.perf_counter() - t0_apsp
                        print(f"    APSP time: {t_apsp:.2f}s  |vuln|={len(vuln_full)}")
                    except MemoryError:
                        D_full = None
                        print("    APSP MemoryError (skipping APSP variants for this graph)")
                else:
                    print(f"    |V|={G.number_of_nodes()} > 5000: skipping full APSP (running LazyBFS variants)")

                # Light preprocessing (no APSP)
                t0_light = time.perf_counter()
                D_M_light, vuln_light = preprocess_light(G, M)
                t_light = time.perf_counter() - t0_light

                est_fn = wrap_estimate_sp(csr)

                # Results: variant → k → {maximin_sp, wall_time}
                var_results = defaultdict(dict)

                for mod_name, needs_apsp, label in VARIANTS:
                    if mod_name not in variant_fns:
                        continue
                    if needs_apsp and D_full is None:
                        print(f"    [{label}] SKIPPED (APSP OOM)")
                        continue
                    fn = variant_fns[mod_name]

                    print(f"    [{label}]", end="", flush=True)

                    if needs_apsp:
                        D_use     = D_full
                        D_M_use   = D_M_full
                        vuln_use  = vuln_full
                        prep_time = t_apsp
                    else:
                        D_use     = {}
                        D_M_use   = D_M_light
                        vuln_use  = vuln_light
                        prep_time = t_light

                    for k in K_VALUES:
                        try:
                            t_start = time.perf_counter()
                            T = fn(
                                G, M, k,
                                pM=pM, pT=pT,
                                model=model_type, tie_rule=tie_rule, delay=delay,
                                R=R_SELECT, R_ratio=R_RATIO, epsilon=EPSILON,
                                estimate_sp=est_fn,
                                D=D_use, D_M=D_M_use,
                                vulnerable_set=vuln_use,
                            )
                            t_select = time.perf_counter() - t_start
                            wall_time = prep_time + t_select

                            # Evaluate quality
                            T_set = (set(T) - set(M))
                            if len(T_set) > k:
                                T_set = set(list(T_set)[:k])

                            # Map vulnerable to CSR indices
                            vuln_indices = [csr.node_to_idx[v] for v in vuln_use
                                            if v in csr.node_to_idx]
                            sp_raw = eval_maximin_sp(csr, M, T_set,
                                                     model_type, pM, pT, R_EVAL)
                            maximin = float(min(
                                sp_raw[csr.node_to_idx[v]] for v in vuln_use
                                if v in csr.node_to_idx
                            )) if vuln_indices else 1.0

                            var_results[mod_name][k] = {
                                "maximin_sp": maximin,
                                "wall_time":  wall_time,
                                "select_time": t_select,
                                "prep_time":  prep_time,
                            }
                            print(f" k={k}✓", end="", flush=True)

                        except Exception as e:
                            print(f" k={k}ERR({e})", end="", flush=True)
                            var_results[mod_name][k] = {"maximin_sp": None, "wall_time": None}

                    print()

                all_results[exp_key] = dict(var_results)
                out_json = os.path.join(RESULTS_DIR, "results_speedup.json")
                with open(out_json, 'w') as f_inc:
                    json.dump({k: dict(v) for k, v in all_results.items()}, f_inc, indent=2, default=str)

                # ── Plots ─────────────────────────────────────────────────────
                out_dir = os.path.join(RESULTS_DIR, exp_key)
                os.makedirs(out_dir, exist_ok=True)

                fig, axes = plt.subplots(1, 3, figsize=(18, 5))

                ax_q   = axes[0]   # maximin SP vs k
                ax_t   = axes[1]   # wall time vs k
                ax_su  = axes[2]   # speedup vs k

                # Reference times from baseline for speedup
                baseline_times = {k: var_results.get("protect", {}).get(k, {}).get("wall_time", None)
                                  for k in K_VALUES}

                for ci, (mod_name, _, label) in enumerate(VARIANTS):
                    if mod_name not in var_results:
                        continue
                    res   = var_results[mod_name]
                    color = COLORS[ci % len(COLORS)]
                    lw    = 2.5 if ci == 0 else 1.6
                    ls    = "-" if ci == 0 else "--"

                    ks = sorted(k for k in K_VALUES if res.get(k, {}).get("maximin_sp") is not None)
                    if not ks:
                        continue

                    msp = [res[k]["maximin_sp"] for k in ks]
                    wt  = [res[k]["wall_time"]  for k in ks]

                    ax_q.plot(ks, msp, marker='o', label=label, color=color, lw=lw, ls=ls)
                    ax_t.plot(ks, wt,  marker='s', label=label, color=color, lw=lw, ls=ls)

                    # Speedup = baseline_time / variant_time
                    su = []
                    for k in ks:
                        bt = baseline_times.get(k)
                        vt = res[k]["wall_time"]
                        if bt and vt and vt > 0:
                            su.append(bt / vt)
                        else:
                            su.append(None)
                    su_valid = [(k, s) for k, s in zip(ks, su) if s is not None]
                    if su_valid:
                        ax_su.plot([x[0] for x in su_valid],
                                   [x[1] for x in su_valid],
                                   marker='^', label=label, color=color, lw=lw, ls=ls)

                # Format axes
                for ax, title, ylabel in [
                    (ax_q,  "Maximin SP vs Budget k\n(Quality — higher is better)",   "Maximin SP"),
                    (ax_t,  "Wall-Clock Time vs Budget k\n(Speed — lower is better)", "Time (s)"),
                    (ax_su, "Speedup vs Baseline v0\n(higher is faster)",              "Speedup (×)"),
                ]:
                    ax.set_xlabel("Budget k", fontsize=11)
                    ax.set_ylabel(ylabel, fontsize=11)
                    ax.set_title(title, fontsize=11)
                    ax.set_xticks(K_VALUES)
                    ax.grid(True, alpha=0.3)
                    ax.legend(fontsize=7, loc='best')

                ax_su.axhline(y=1.0, color='black', lw=1.2, ls=':', label='baseline (1×)')
                fig.suptitle(f"{net_name} | {model_name} | M={place_mode}", fontsize=13, fontweight='bold')
                plt.tight_layout()
                out_path = os.path.join(out_dir, "speedup_comparison.png")
                plt.savefig(out_path, dpi=140, bbox_inches='tight')
                plt.close()
                print(f"    → Saved: {out_path}")

                # Also save a focused quality-vs-k and time-vs-k separately
                for suffix, ax_data in [("maximin_vs_k", ax_q), ("time_vs_k", ax_t)]:
                    fig2, ax2 = plt.subplots(figsize=(8, 5))
                    for ci, (mod_name, _, label) in enumerate(VARIANTS):
                        if mod_name not in var_results:
                            continue
                        res   = var_results[mod_name]
                        color = COLORS[ci % len(COLORS)]
                        lw    = 2.5 if ci == 0 else 1.6
                        ls    = "-" if ci == 0 else "--"
                        key   = "maximin_sp" if "maximin" in suffix else "wall_time"
                        ks    = sorted(k for k in K_VALUES if res.get(k, {}).get(key) is not None)
                        vals  = [res[k][key] for k in ks]
                        ax2.plot(ks, vals, marker='o', label=label, color=color, lw=lw, ls=ls)
                    ax2.set_xlabel("Budget k")
                    ylabel2 = "Maximin SP" if "maximin" in suffix else "Wall-Clock Time (s)"
                    ax2.set_ylabel(ylabel2)
                    ax2.set_title(f"{ylabel2} vs k | {net_name} | {model_name} | {place_mode}")
                    ax2.set_xticks(K_VALUES)
                    ax2.grid(True, alpha=0.3)
                    ax2.legend(fontsize=8)
                    plt.tight_layout()
                    plt.savefig(os.path.join(out_dir, f"{suffix}.png"), dpi=140, bbox_inches='tight')
                    plt.close()

    # ── Save all raw results ──────────────────────────────────────────────────
    # Convert nested defaultdict to plain dict for JSON
    def convert(obj):
        if isinstance(obj, defaultdict):
            return {k: convert(v) for k, v in obj.items()}
        if isinstance(obj, dict):
            return {k: convert(v) for k, v in obj.items()}
        return obj

    out_json = os.path.join(RESULTS_DIR, "results_speedup.json")
    with open(out_json, 'w') as f:
        json.dump(convert(all_results), f, indent=2, default=str)
    print(f"\n✓ Raw results saved to {out_json}")

    # ── Summary table ─────────────────────────────────────────────────────────
    print("\n" + "=" * 62)
    print("  SUMMARY (k=25, first experiment config)")
    print("=" * 62)
    first_key = next(iter(all_results), None)
    if first_key:
        base_t = None
        for mod_name, _, label in VARIANTS:
            rec = all_results[first_key].get(mod_name, {}).get(25, {})
            msp = rec.get("maximin_sp")
            wt  = rec.get("wall_time")
            if mod_name == "protect":
                base_t = wt
            if msp is not None and wt is not None:
                su = f"{base_t/wt:.2f}×" if (base_t and wt) else "—"
                print(f"  {label:<20s}  maximin={msp:.4f}  time={wt:.3f}s  speedup={su}")

    print("\n✓ Experiment complete.")
    print(f"  Plots in: {RESULTS_DIR}")


if __name__ == "__main__":
    run_experiment()
