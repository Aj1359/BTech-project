"""Diagnose ARGUS vs PROTECT on facebook_combined__COICM__Highest_Degree"""
import os, sys
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import numpy as np
import importlib.util
from experiment_argus import preprocess, make_est_fn, load_networks
from placem import place_m
from sim_engine import GraphCSR, estimate_sp_engine

nets = load_networks()
G = nets['facebook_combined']
M_set, _, _ = place_m(G, mode='Highest_Degree', seed=42)
M = list(M_set)
D_full, D_M, vuln = preprocess(G, M, full_apsp=True)
csr = GraphCSR(G)
est_fn = make_est_fn(csr)
pM, pT, model = 0.1, 0.1, 'COICM'
deg_map = dict(G.degree())

def load_algo(name):
    path = os.path.join(r'e:\btp\algos', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name + '_diag', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds

protect_fn = load_algo('protect')
argus_fn   = load_algo('argus')

common = dict(pM=pM, pT=pT, model=model, R=30, epsilon=0.05,
              estimate_sp=est_fn, D_M=D_M, vulnerable_set=vuln, groups=[0,1])

T_p = protect_fn(G, M, 25, D=D_full, **common)
T_a_swap = argus_fn(G, M, 25, D={}, max_swap_rounds=1, **common)
T_a_noswap = argus_fn(G, M, 25, D={}, max_swap_rounds=0, **common)

def eval_all(name, T):
    print(f"\n=== {name} ===")
    for k in [5, 10, 15, 20, 25]:
        raw = estimate_sp_engine(csr, set(M), set(T[:k]), model_type=model, pM=pM, pT=pT, R_runs=300, base_seed=55555)
        sp = {csr.idx_to_node[i]: float(raw[i]) for i in range(csr.num_nodes)}
        mm = min(sp[v] for v in vuln if v in sp)
        avg = np.mean([sp[v] for v in vuln if v in sp])
        print(f"  k={k:2d}: mm={mm:.4f}  avg={avg:.4f}")

eval_all("PROTECT", T_p)
eval_all("ARGUS (no swap)", T_a_noswap)
eval_all("ARGUS (with swap)", T_a_swap)

print("\nFirst 15 seeds comparison:")
for i in range(15):
    print(f"  {i+1:2d}: P={T_p[i]:4d}(deg={deg_map[T_p[i]]:4d}) | A_noswap={T_a_noswap[i]:4d}(deg={deg_map[T_a_noswap[i]]:4d}) | A_swap={T_a_swap[i]:4d}(deg={deg_map[T_a_swap[i]]:4d})")
