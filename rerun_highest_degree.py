"""Re-run ONLY Highest_Degree (10 configs, all 6 algos) after placem.py fix, and merge into results_argus.json"""
import os, sys, json
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import experiment_argus as exp

results_path = os.path.join(exp.RESULTS_DIR, 'results_argus.json')
existing = json.load(open(results_path)) if os.path.exists(results_path) else {}

exp.PLACEMENTS = ['Highest_Degree']
exp.run()

new_data = json.load(open(results_path))
existing.update(new_data)
with open(results_path, 'w') as f:
    json.dump(existing, f, indent=2)

# Print full 30-config summary
print("\n" + "=" * 64)
print("  MERGED 30-CONFIG SUMMARY: ARGUS vs PROTECT at k=25")
print("=" * 64)
k_max = str(max(exp.K_VALUES))
wins = ties = losses = 0
for exp_key, var_res in existing.items():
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
print(f"\n  Wins: {wins} | Ties: {ties} | Losses: {losses}  (Total keys: {len(existing)})")
