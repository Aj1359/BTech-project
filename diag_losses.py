"""Diagnose why ARGUS lost on ca-GrQc__MCICM_HighP__Highest_Degree and ca-GrQc__COICM__Minority"""
import os, sys
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import numpy as np
import importlib.util
from experiment_argus import preprocess, make_est_fn, load_networks
from placem import place_m
from sim_engine import GraphCSR, estimate_sp_engine

nets = load_networks()
G = nets['ca-GrQc']
csr = GraphCSR(G)
est_fn = make_est_fn(csr)
deg_map = dict(G.degree())

def load_algo(name):
    path = os.path.join(r'e:\btp\algos', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name + '_diag2', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds

protect_fn = load_algo('protect')
argus_fn   = load_algo('argus')

for place_mode, model_name, pM, pT in [
    ('Highest_Degree', 'MCICM_HighP', 0.1, 0.3),
    ('Minority',       'COICM',       0.1, 0.1),
]:
    print(f"\n====================================================")
    print(f"ca-GrQc | {model_name} | {place_mode} (pM={pM}, pT={pT})")
    print(f"====================================================")
    M_set, _, _ = place_m(G, mode=place_mode, seed=42)
    M = list(M_set)
    D_full, D_M, vuln = preprocess(G, M, full_apsp=True)
    common = dict(pM=pM, pT=pT, model='COICM', R=30, epsilon=0.05,
                  estimate_sp=est_fn, D_M=D_M, vulnerable_set=vuln, groups=[0,1])

    T_p = protect_fn(G, M, 25, D=D_full, **common)
    T_a_swap = argus_fn(G, M, 25, D={}, max_swap_rounds=1, **common)
    T_a_noswap = argus_fn(G, M, 25, D={}, max_swap_rounds=0, **common)

    for name, T in [("PROTECT", T_p), ("ARGUS (no swap)", T_a_noswap), ("ARGUS (with swap)", T_a_swap)]:
        raw = estimate_sp_engine(csr, set(M), set(T), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
        sp = {csr.idx_to_node[i]: float(raw[i]) for i in range(csr.num_nodes)}
        mm = min(sp[v] for v in vuln if v in sp)
        avg = np.mean([sp[v] for v in vuln if v in sp])
        print(f"  {name:<18s} k=25: mm={mm:.4f}  avg={avg:.4f}  T[:5]={T[:5]}")
    print(f"  Swap changed T? {T_a_swap != T_a_noswap}")
    for k in [5, 10, 15, 20, 25]:
        rp = estimate_sp_engine(csr, set(M), set(T_p[:k]), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
        ra = estimate_sp_engine(csr, set(M), set(T_a_noswap[:k]), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
        mp = min(float(rp[csr.node_to_idx[v]]) for v in vuln)
        ma = min(float(ra[csr.node_to_idx[v]]) for v in vuln)
        print(f"    k={k:2d}: P={mp:.4f} vs A_noswap={ma:.4f} ({ma-mp:+.4f})")
