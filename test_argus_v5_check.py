"""Quick verification of updated argus.py on the 4 hard loss configs + email-Eu-core"""
import os, sys, time
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import numpy as np
import networkx as nx
import importlib.util
from experiment_argus import preprocess, make_est_fn, load_networks
from placem import place_m
from sim_engine import GraphCSR, estimate_sp_engine

def load_algo(name):
    path = os.path.join(r'e:\btp\algos', f'{name}.py')
    spec = importlib.util.spec_from_file_location(name + '_v5chk', path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.get_seeds

nets = load_networks()
protect_fn = load_algo('protect')
argus_fn   = load_algo('argus')

tests = [
    ('email-Eu-core',     'Highest_Degree', 'COICM',       0.1, 0.1),
    ('ca-GrQc',           'Highest_Degree', 'MCICM_HighP', 0.1, 0.3),
    ('ca-GrQc',           'Minority',       'COICM',       0.1, 0.1),
    ('facebook_combined', 'Highest_Degree', 'COICM',       0.1, 0.1),
    ('facebook_combined', 'Minority',       'MCICM_HighP', 0.1, 0.3),
]

for net_name, place_mode, model_name, pM, pT in tests:
    G = nets[net_name]
    if not nx.get_node_attributes(G, 'group'):
        rng = np.random.RandomState(42)
        assigns = rng.choice([0, 1], size=G.number_of_nodes(), p=[0.8, 0.2])
        for i, v in enumerate(G.nodes()):
            G.nodes[v]['group'] = int(assigns[i])
    csr = GraphCSR(G)
    est_fn = make_est_fn(csr)
    M_set, _, _ = place_m(G, mode=place_mode, seed=42)
    M = list(M_set)
    D_full, D_M, vuln = preprocess(G, M, full_apsp=True)
    common = dict(pM=pM, pT=pT, model='COICM', R=30, epsilon=0.05,
                  estimate_sp=est_fn, D_M=D_M, vulnerable_set=vuln, groups=[0,1])

    T_p = protect_fn(G, M, 25, D=D_full, **common)
    T_a = argus_fn(G, M, 25, D={}, **common)

    print(f"\n=== {net_name}__{model_name}__{place_mode} ===")
    for k in [5, 10, 15, 20, 25]:
        rp = estimate_sp_engine(csr, set(M), set(T_p[:k]), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
        ra = estimate_sp_engine(csr, set(M), set(T_a[:k]), model_type='COICM', pM=pM, pT=pT, R_runs=300, base_seed=55555)
        mp = min(float(rp[csr.node_to_idx[v]]) for v in vuln)
        ma = min(float(ra[csr.node_to_idx[v]]) for v in vuln)
        sign = "✅" if ma > mp + 0.001 else ("➖" if abs(ma-mp) <= 0.001 else "❌")
        print(f"  k={k:2d}: P={mp:.4f}  A={ma:.4f}  ({ma-mp:+.4f}) {sign}")
