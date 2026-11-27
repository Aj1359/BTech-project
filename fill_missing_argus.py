"""Fill in the 1 missing config (ca-AstroPh__COICM__Highest_Degree) in results_argus.json"""
import os, sys, json, time
sys.path.insert(0, r'e:\btp')
sys.path.insert(0, r'e:\btp\algos')

import experiment_argus as exp

orig_load = exp.load_networks
def mini_load():
    nets = orig_load()
    return {k: v for k, v in nets.items() if k == 'ca-AstroPh'}

exp.load_networks = mini_load
exp.PLACEMENTS = ['Highest_Degree']
exp.MODEL_CONFIGS = [('COICM', {'pM': 0.1, 'pT': 0.1})]

# Temporarily point RESULTS_DIR to a temp dir or let it overwrite only that config's plot,
# and merge into existing results_argus.json
existing_path = os.path.join(exp.RESULTS_DIR, 'results_argus.json')
existing = json.load(open(existing_path))

exp.run()

new_data = json.load(open(existing_path))
existing.update(new_data)
with open(existing_path, 'w') as f:
    json.dump(existing, f, indent=2)
print("Merged ca-AstroPh__COICM__Highest_Degree into results_argus.json. Total keys:", len(existing))
