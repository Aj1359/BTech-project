"""
Shared setup for the study scripts in experiments/.

Each study builds settings the same way run_experiments.py does (LCC of the network,
M placed from the Louvain communities, baseline sp0 with T = empty, vulnerable set
sp0 < 1, binary protected/unprotected groups, same algorithm keyword defaults), so
study numbers are comparable with the main benchmark.

Results are appended to a JSON-lines file, one record per finished unit of work,
so a study can be stopped at any time and restarted: finished keys are skipped.
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np                                                    # noqa: E402
import networkx as nx                                                 # noqa: E402

from fairspread import sim_engine as se                               # noqa: E402
from fairspread.algo_wrapper import AlgoManager, PREFIX_REUSABLE_ALGOS  # noqa: E402
from run_experiments import (                                         # noqa: E402
    DATASETS, assign_binary_groups, assign_communities, load_and_extract_lcc, select_m_seeds)

STUDY_DIR = os.path.join(ROOT, "results", "studies")
PLACEMENTS = ["highdeg", "random", "majority", "minority", "split_prop"]
EVAL_SEED = 12345
BASE_SEED = 12345

# Same keyword defaults as run_experiments.run_experiment_pipeline
ALGO_DEFAULTS = dict(L=25, R_cand=150, R_base=500, p_frac=0.20, theta=None,
                     phi_jump=0.80, phi_walk=0.70, eta=0.7, tau=2.0,
                     eps=0.05, gamma=0.15, tail_frac=0.05)

_MGR = None


def algo_manager():
    global _MGR
    if _MGR is None:
        _MGR = AlgoManager()
    return _MGR


def model_probs(model, alpha):
    return (alpha, alpha) if model == "COICM" else (alpha, 1.0)


class Net:
    """A network with its CSR form and Louvain communities (loaded once per process)."""
    _cache = {}

    def __init__(self, name, G, alpha, communities):
        self.name = name
        self.G = G
        self.alpha = alpha
        self.csr = se.GraphCSR(G)
        self.communities = communities

    @classmethod
    def load(cls, name):
        if name not in cls._cache:
            ds = next(d for d in DATASETS if d["name"] == name)
            G = load_and_extract_lcc(os.path.join(ROOT, "networks", ds["file"]), ds.get("directed", False))
            comm = assign_communities(G, seed=42)
            cls._cache[name] = cls(name, G, ds["alpha"], comm)
        return cls._cache[name]

    @classmethod
    def from_graph(cls, name, G, alpha, communities):
        return cls(name, G, alpha, communities)


class Setting:
    """
    One (network, model, M placement) instance: M, baseline sp0, vulnerable set,
    fairness groups and (on demand) the distance matrices.

    groups: "binary" (protected = worst half of vulnerable by sp0, as in the main
    benchmark) or a {node: label} dict (e.g. true demographic groups).
    """

    def __init__(self, net, model, m_mode, R=1000, m_size=10, groups="binary", place_groups=None):
        self.net = net
        self.G = net.G
        self.csr = net.csr
        self.model = model
        self.m_mode = m_mode
        self.R = R
        self.pM, self.pT = model_probs(model, net.alpha)
        self.M = select_m_seeds(self.G, m_size, mode=m_mode,
                                groups=place_groups or net.communities, seed=42)
        self.sp0 = se.estimate_sp_engine(self.csr, self.M, set(), model_type=model, pM=self.pM, pT=self.pT,
                                         R_runs=R, base_seed=BASE_SEED)
        n = self.G.number_of_nodes()
        self.vuln = [v for v in range(n) if v not in self.M and self.sp0[v] < 1.0] or \
                    [v for v in range(n) if v not in self.M]
        if groups == "binary":
            self.groups = assign_binary_groups(self.G, self.M, self.sp0, self.vuln, split_quantile=0.5)
        else:
            self.groups = dict(groups)
            nx.set_node_attributes(self.G, self.groups, "group")
        self.unique_groups = sorted(set(self.groups.values()))
        self._D = None

    @property
    def key(self):
        return f"{self.net.name}|{self.model}|{self.m_mode}"

    def distances(self):
        if self._D is None:
            self._D = se.compute_distances_bfs(self.G, self.M)
        return self._D

    def select(self, algo_id, k, delay=0, tie_rule="truth", estimate_sp=None, D_M=None,
               rng_seed=None, algo_rng_seed=None, **overrides):
        """Seeds from one algorithm (budget k) and the selection time in seconds."""
        nx.set_node_attributes(self.G, self.groups, "group")     # algorithms read G's 'group'
        D, DM = self.distances()
        kw = dict(ALGO_DEFAULTS)
        kw.update(overrides)
        mgr = algo_manager()
        t = time.time()
        T = mgr.run_algo(
            algo_id, self.G, self.M, k,
            {"pM": self.pM, "pT": self.pT, "model": self.model, "delay": delay, "tie_rule": tie_rule},
            R_select=self.R, rng_seed=42 + k if rng_seed is None else rng_seed, algo_rng_seed=algo_rng_seed,
            D=D, D_M=DM if D_M is None else D_M, vulnerable_set=set(self.vuln),
            groups=self.unique_groups, estimate_sp=estimate_sp or se.estimate_sp_engine,
            csr=self.csr, **kw)
        return [int(x) for x in T], time.time() - t

    def evaluate(self, T, delay=0, tie_rule="truth", R_eval=None, groups=None):
        m = se.evaluate_metrics_engine(
            self.G, self.csr, self.M, T, groups or self.groups, self.sp0, self.vuln,
            model_type=self.model, pM=self.pM, pT=self.pT, tie_rule=tie_rule, delay_r=delay,
            R_eval=R_eval or self.R, eval_seed=EVAL_SEED)
        return m

    def sp(self, T, delay=0, tie_rule="truth", R_eval=None):
        return se.estimate_sp_engine(self.csr, self.M, T, model_type=self.model, pM=self.pM, pT=self.pT,
                                     tie_rule=tie_rule, delay_r=delay, R_runs=R_eval or self.R,
                                     base_seed=EVAL_SEED)


def tail_stats(sp, vuln):
    """Maximin, mean of the lowest 5% and 10% of sp over the vulnerable nodes."""
    x = np.sort(np.asarray(sp, dtype=float)[np.asarray(vuln)])
    n = len(x)
    return {
        "maximin": float(x[0]),
        "bottom5": float(x[:max(1, int(0.05 * n))].mean()),
        "bottom10": float(x[:max(1, int(0.10 * n))].mean()),
        "mean": float(x.mean()),
    }


def saved_fraction(sp, sp0, vuln):
    v = np.asarray(vuln)
    base = float((1.0 - np.asarray(sp0, dtype=float)[v]).sum())
    if base <= 0:
        return 1.0
    return 1.0 - float((1.0 - np.asarray(sp, dtype=float)[v]).sum()) / base


class ResultStore:
    """Append-only JSON-lines store keyed by a string; reloads finished keys on start."""

    def __init__(self, path):
        self.path = path
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.records = {}
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue                 # a line cut short by a kill: redo that unit
                    self.records[r["key"]] = r

    def has(self, key):
        return key in self.records

    def add(self, key, record):
        record = dict(record, key=key, finished=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.records[key] = record

    def __iter__(self):
        return iter(self.records.values())


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)
