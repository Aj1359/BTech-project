"""Quick test of SmartDistanceMatrix fix + ARGUS vs PROTECT on facebook_combined"""
import os, sys, time
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import experiment_argus as exp

orig_load = exp.load_networks
def mini_load():
    nets = orig_load()
    return {k: v for k, v in nets.items() if 'facebook' in k}
exp.load_networks = mini_load
exp.PLACEMENTS = ['Highest_Degree']
exp.MODEL_CONFIGS = [('COICM', {'pM': 0.1, 'pT': 0.1})]
exp.R_SELECT = 30
exp.R_EVAL = 300
exp.ALGOS = [
    ('protect', 'PROTECT (baseline)', True,  '#2c3e50', '-',  2.5),
    ('argus',   'ARGUS (ours)',        False, '#e74c3c', '-',  2.8),
]
t0 = time.perf_counter()
exp.run()
print(f"\nTotal elapsed: {time.perf_counter() - t0:.2f}s")
