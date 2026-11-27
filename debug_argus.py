"""Debug: compare PROTECT vs ARGUS seeds at each k step"""
import os, sys
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import networkx as nx
import numpy as np
import importlib.util
from experiment_argus import preprocess, make_est_fn, load_networks
from placem import place_m
from sim_engine import GraphCSR, estimate_sp_engine

nets = load_networks()
G = nets['email-Eu-core']
M_set, _, _ = place_m(G, mode='Highest_Degree', seed=42)
M = list(M_set)
D_full, D_M, vuln = preprocess(G, M, full_apsp=True)
csr = GraphCSR(G)
est_fn = make_est_fn(csr)
pM, pT, model = 0.1, 0.1, 'COICM'
deg_map = dict(G.degree())
vuln_list = list(vuln)

def load_algo(name):
    path = os.path.join(r'e:\btp\algos', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name + '_fresh2', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds

protect_fn = load_algo('protect')
argus_fn   = load_algo('argus')

common = dict(pM=pM, pT=pT, model=model, R=20, epsilon=0.05,
              estimate_sp=est_fn, D_M=D_M, vulnerable_set=vuln, groups=[0,1])

T_protect = protect_fn(G, M, 25, D=D_full, **common)
T_argus   = argus_fn(G, M, 25, D={}, **common)

print("Step  PROTECT                    ARGUS")
print("      node  deg              node  deg")
for i in range(25):
    p = T_protect[i] if i < len(T_protect) else '-'
    a = T_argus[i]   if i < len(T_argus)   else '-'
    pd = deg_map.get(p, 0) if p != '-' else 0
    ad = deg_map.get(a, 0) if a != '-' else 0
    print(f"  {i+1:2d}  {p:5}  ({pd:3d})           {a:5}  ({ad:3d})")

# Evaluate each subset
print("\n k   PROTECT  ARGUS")
for k in [5, 10, 15, 20, 25]:
    raw_p = estimate_sp_engine(csr, set(M), set(T_protect[:k]), model_type=model, pM=pM, pT=pT, R_runs=200, base_seed=99)
    sp_p = {csr.idx_to_node[i]: float(raw_p[i]) for i in range(csr.num_nodes)}
    mm_p = min(sp_p[v] for v in vuln if v in sp_p)
    
    raw_a = estimate_sp_engine(csr, set(M), set(T_argus[:k]), model_type=model, pM=pM, pT=pT, R_runs=200, base_seed=99)
    sp_a = {csr.idx_to_node[i]: float(raw_a[i]) for i in range(csr.num_nodes)}
    mm_a = min(sp_a[v] for v in vuln if v in sp_a)
    print(f"{k:2d}   {mm_p:.4f}   {mm_a:.4f}  {'✅' if mm_a > mm_p+0.001 else ('➖' if abs(mm_a-mm_p)<0.001 else '❌')}")
