"""Re-run ONLY updated ARGUS across all 30 configs, update results_argus.json and plots."""
import os, sys, json, time
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import numpy as np
import networkx as nx
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import experiment_argus as exp
from placem import place_m
from sim_engine import GraphCSR

results_path = os.path.join(exp.RESULTS_DIR, 'results_argus.json')
all_results = json.load(open(results_path))

argus_fn = exp.load_algo('argus')
nets = exp.load_networks()

for net_name, G in nets.items():
    if not nx.get_node_attributes(G, 'group'):
        rng = np.random.RandomState(42)
        assigns = rng.choice([0, 1], size=G.number_of_nodes(), p=[0.8, 0.2])
        for i, v in enumerate(G.nodes()):
            G.nodes[v]['group'] = int(assigns[i])

    csr = GraphCSR(G)
    est_fn = exp.make_est_fn(csr)

    for place_mode in exp.PLACEMENTS:
        M_set, _, _ = place_m(G, mode=place_mode, seed=42)
        M = list(M_set)

        for model_name, params in exp.MODEL_CONFIGS:
            model_type = params.get("model", "COICM") if "model" in params else model_name.split("_")[0]
            if "MCICM" in model_name:
                model_type = "COICM"
            pM = params["pM"]
            pT = params["pT"]

            exp_key = f"{net_name}__{model_name}__{place_mode}"
            _, D_M, vuln = exp.preprocess(G, M, full_apsp=False)
            if not vuln:
                continue

            print(f"\n>>> {exp_key}  |V|={G.number_of_nodes()}  |M|={len(M)}", flush=True)
            t0 = time.perf_counter()
            k_max = max(exp.K_VALUES)
            T_full = argus_fn(
                G, M, k_max,
                pM=pM, pT=pT, model=model_type,
                R=exp.R_SELECT, epsilon=0.05, lam=0.5,
                estimate_sp=est_fn, D={}, D_M=D_M,
                vulnerable_set=vuln,
                groups=list(set(nx.get_node_attributes(G, 'group').values())),
            )
            elapsed = time.perf_counter() - t0
            T_clean = [t for t in T_full if t not in M]

            if exp_key not in all_results:
                all_results[exp_key] = {}
            all_results[exp_key]["argus"] = {}

            for k in exp.K_VALUES:
                T_k = set(T_clean[:k])
                time_k = (elapsed / max(1, len(T_clean))) * min(k, len(T_clean)) if T_clean else 0.0
                mm, avg, _ = exp.eval_maximin(csr, M, T_k, model_type, pM, pT, vuln, exp.R_EVAL)
                all_results[exp_key]["argus"][str(k)] = {
                    "maximin_sp": float(mm),
                    "avg_sp": float(avg),
                    "wall_time": float(time_k),
                    "T": list(T_k),
                }
                print(f" k={k}({mm:.3f})", end="", flush=True)
            print(f"  [{elapsed:.1f}s]")

            # Regenerate plot
            var_res = all_results[exp_key]
            out_dir = os.path.join(exp.RESULTS_DIR, exp_key)
            os.makedirs(out_dir, exist_ok=True)
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            ax_mm, ax_avg = axes
            for mod, label, needs_D, color, ls, lw in exp.ALGOS:
                if mod not in var_res:
                    continue
                res = var_res[mod]
                ks_mm  = sorted(k for k in exp.K_VALUES if res.get(str(k)) and res[str(k)].get("maximin_sp") is not None)
                ks_avg = sorted(k for k in exp.K_VALUES if res.get(str(k)) and res[str(k)].get("avg_sp") is not None)
                if not ks_mm:
                    continue
                mm_vals  = [res[str(k)]["maximin_sp"] for k in ks_mm]
                avg_vals = [res[str(k)]["avg_sp"]     for k in ks_avg]
                marker = 'o' if mod in ('argus', 'protect') else 's'
                ax_mm.plot(ks_mm,  mm_vals,  marker=marker, label=label, color=color, lw=lw, ls=ls, ms=5 + (mod == 'argus'))
                ax_avg.plot(ks_avg, avg_vals, marker=marker, label=label, color=color, lw=lw, ls=ls, ms=5 + (mod == 'argus'))
            for ax, metric, ylabel in [(ax_mm, "Maximin SP", "Maximin SP (↑ better)"), (ax_avg, "Average SP", "Average SP (↑ better)")]:
                ax.set_xlabel("Budget k", fontsize=12)
                ax.set_ylabel(ylabel, fontsize=12)
                ax.set_title(f"{metric} vs k\n{net_name} | {model_name} | M={place_mode}", fontsize=11)
                ax.set_xticks(exp.K_VALUES)
                ax.grid(True, alpha=0.25)
                ax.legend(fontsize=8, loc='lower right')
            plt.suptitle("ARGUS vs PROTECT: Primary Metric Comparison", fontsize=13, fontweight='bold', y=1.01)
            plt.tight_layout()
            plt.savefig(os.path.join(out_dir, "maximin_vs_k.png"), dpi=150, bbox_inches='tight')
            plt.close()

with open(results_path, 'w') as f:
    json.dump(all_results, f, indent=2)

print("\n" + "=" * 64)
print("  FINAL SUMMARY: ARGUS vs PROTECT at k=max across all configs")
print("=" * 64)
k_max = str(max(exp.K_VALUES))
wins = ties = losses = 0
for exp_key, var_res in all_results.items():
    p = (var_res.get("protect", {}).get(k_max) or {}).get("maximin_sp")
    a = (var_res.get("argus",   {}).get(k_max) or {}).get("maximin_sp")
    if p is None or a is None:
        continue
    d = a - p
    outcome = "✅ WIN" if d > 0.001 else ("➖ TIE" if abs(d) <= 0.001 else "❌ LOSS")
    print(f"  {exp_key:<45s}  P={p:.4f}  A={a:.4f}  Δ={d:+.4f}  {outcome}")
    if d > 0.001:    wins += 1
    elif d < -0.001: losses += 1
    else:            ties += 1
print(f"\n  Wins: {wins} | Ties: {ties} | Losses: {losses}")
