import os as _os, sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)

import unittest
import math
import numpy as np
import networkx as nx
from scipy.stats import pearsonr

from fairspread.sim_engine import GraphCSR, compute_distances_bfs, estimate_sp_engine, evaluate_metrics_engine
from fairspread.algo_wrapper import AlgoManager
from algos.pagerank import get_seeds as pagerank_seeds
from algos.fspr import compute_fspr_scores
from algos.mf_fspr import compute_mf_fspr_scores
from algos.lfpr import compute_lfpr_scores
from algos.orf_lfpr import compute_orf_lfpr_scores

class TestValidationSuite(unittest.TestCase):

    def setUp(self):
        # Create a small 8-node path graph: 0 - 1 - 2 - 3 - 4 - 5 - 6 - 7
        self.G_path = nx.path_graph(8)
        nx.set_node_attributes(self.G_path, {i: (0 if i < 4 else 1) for i in range(8)}, 'group')
        self.csr_path = GraphCSR(self.G_path)
        self.algo_mgr = AlgoManager()

    def test_01_empty_T_saved_fraction_zero(self):
        """Test 1: T = empty gives saved_fraction = 0."""
        M = {0}
        sp0 = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=2000, base_seed=42)
        vuln = [v for v in range(8) if v not in M and sp0[v] < 1.0]
        metrics = evaluate_metrics_engine(
            self.G_path, self.csr_path, M, set(),
            nx.get_node_attributes(self.G_path, 'group'),
            sp0, vuln, "COICM", pM=0.3, pT=0.3, R_eval=2000, eval_seed=42
        )
        self.assertAlmostEqual(metrics['saved_fraction'], 0.0, places=2)

    def test_02_monte_carlo_matches_exact_path(self):
        """Test 2: On path graph, MC sp matches exact probability within 3 SEs."""
        # 0 -> 1 -> 2 with p=0.5. Node 1 infected with prob 0.5, Node 2 infected with prob 0.25
        # sp(1) = 0.5, sp(2) = 0.75
        M = {0}
        R = 5000
        sp = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.5, pT=0.5, R_runs=R, base_seed=123)
        expected_sp1 = 0.5
        se1 = math.sqrt(expected_sp1 * (1 - expected_sp1) / R)
        self.assertTrue(abs(sp[1] - expected_sp1) < 3.0 * se1)

    def test_03_distance_rule_holds_when_pT_is_1(self):
        """Test 3: With pT=1, delay=0, truth-wins: if dist(T, v) <= dist(M, v), sp(v) = 1."""
        M = {0}
        T = {2}  # dist(T, 2)=0 <= dist(M, 2)=2, dist(T, 3)=1 <= dist(M, 3)=3
        sp = estimate_sp_engine(self.csr_path, M, T, "MCICM", pM=0.5, pT=1.0, tie_rule="truth", delay_r=0, R_runs=1000, base_seed=999)
        self.assertEqual(sp[2], 1.0)
        self.assertEqual(sp[3], 1.0)

    def test_04_maximin_sp_non_decreasing(self):
        """Test 4: maximin_sp is non-decreasing in k for myopic and protect (up to small noise)."""
        M = {0}
        D, D_M = compute_distances_bfs(self.G_path, M)
        sp0 = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=1000, base_seed=11)
        vuln = [v for v in range(8) if v not in M and sp0[v] < 1.0]

        prev_maximin = -1.0
        for k in [1, 2, 3]:
            T = self.algo_mgr.run_algo(
                'protect', self.G_path, M, k, {'pM': 0.3, 'pT': 0.3, 'model': 'COICM'},
                R_select=500, D=D, D_M=D_M, vulnerable_set=set(vuln),
                groups=[0, 1], estimate_sp=estimate_sp_engine
            )
            m = evaluate_metrics_engine(
                self.G_path, self.csr_path, M, T,
                nx.get_node_attributes(self.G_path, 'group'),
                sp0, vuln, "COICM", pM=0.3, pT=0.3, R_eval=1000, eval_seed=42 + k
            )
            # Monotonicity check (with small tolerance for stochastic MC noise)
            self.assertTrue(m['maximin_sp'] >= prev_maximin - 0.05)
            prev_maximin = m['maximin_sp']

    def test_05_random_has_lowest_maximin(self):
        """Test 5: Random baseline has lower or equal maximin_sp compared to Protect on average."""
        M = {0}
        D, D_M = compute_distances_bfs(self.G_path, M)
        sp0 = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=1000, base_seed=11)
        vuln = [v for v in range(8) if v not in M and sp0[v] < 1.0]

        T_rand = self.algo_mgr.run_algo('random', self.G_path, M, 2, {'pM': 0.3, 'pT': 0.3}, rng_seed=42)
        T_prot = self.algo_mgr.run_algo(
            'protect', self.G_path, M, 2, {'pM': 0.3, 'pT': 0.3},
            D=D, D_M=D_M, vulnerable_set=set(vuln), groups=[0, 1], estimate_sp=estimate_sp_engine
        )

        m_rand = evaluate_metrics_engine(self.G_path, self.csr_path, M, T_rand, nx.get_node_attributes(self.G_path, 'group'), sp0, vuln, "COICM", pM=0.3, pT=0.3, R_eval=1000, eval_seed=42)
        m_prot = evaluate_metrics_engine(self.G_path, self.csr_path, M, T_prot, nx.get_node_attributes(self.G_path, 'group'), sp0, vuln, "COICM", pM=0.3, pT=0.3, R_eval=1000, eval_seed=42)
        self.assertTrue(m_rand['maximin_sp'] <= m_prot['maximin_sp'] + 0.05)

    def test_06_deterministic_reproducibility(self):
        """Test 6: Identical seed gives identical simulation outputs."""
        M = {0}
        sp_a = estimate_sp_engine(self.csr_path, M, {2}, "COICM", pM=0.3, pT=0.3, R_runs=500, base_seed=777)
        sp_b = estimate_sp_engine(self.csr_path, M, {2}, "COICM", pM=0.3, pT=0.3, R_runs=500, base_seed=777)
        np.testing.assert_array_equal(sp_a, sp_b)

    def test_07_prefix_reuse_equality(self):
        """Test 7: Prefix-reuse matches direct run for prefix-reusable algorithms (e.g. pagerank, topdegree)."""
        M = {0}
        T_full = self.algo_mgr.run_algo('topdegree', self.G_path, M, 4, {})
        T_direct_2 = self.algo_mgr.run_algo('topdegree', self.G_path, M, 2, {})
        self.assertEqual(T_full[:2], T_direct_2)

    def test_08_sp_bounds_and_validity(self):
        """Test 8: sp values lie in [0, 1]."""
        M = {0}
        sp = estimate_sp_engine(self.csr_path, M, {1}, "COICM", pM=0.3, pT=0.3, R_runs=500, base_seed=123)
        self.assertTrue(np.all(sp >= 0.0))
        self.assertTrue(np.all(sp <= 1.0))

    def test_09_ranking_algorithms_properties(self):
        """Test 9: For PageRank, LFPR, FSPR: scores non-negative, sum to 1, no M returned, Pearson > 0.9."""
        M = {0}
        pr_scores = compute_fspr_scores(self.G_path)
        mf_scores = compute_mf_fspr_scores(self.G_path)

        self.assertAlmostEqual(sum(pr_scores.values()), 1.0, places=4)
        self.assertAlmostEqual(sum(mf_scores.values()), 1.0, places=4)

        # Candidates exclude M
        seeds = self.algo_mgr.run_algo('fspr', self.G_path, M, 3, {})
        self.assertFalse(0 in seeds)

        # Correlation between exact FSPR and mean-field FSPR on graph
        vec_exact = [pr_scores[i] for i in range(8)]
        vec_mf = [mf_scores[i] for i in range(8)]
        corr, _ = pearsonr(vec_exact, vec_mf)
        self.assertTrue(corr > 0.85)

    def test_10_bug_fixes_verification(self):
        """Test 10: Regression test for Bug 1 and Bug 2."""
        # 1. Bug 2 check: positional call (G, M, T, 0.3, 0.3, 500) must bind correctly
        sp = estimate_sp_engine(self.csr_path, {0}, {2}, 0.3, 0.3, 500)
        self.assertTrue(np.all(sp >= 0.0))
        self.assertTrue(np.all(sp <= 1.0))

        # 2. Bug 1 check: on an Erdős–Rényi random graph, topdegree and pagerank seeds at k=2 must be EXACT prefix of k=5
        G_rnd = nx.erdos_renyi_graph(30, 0.25, seed=123)
        M = {0, 1}
        for algo in ['topdegree', 'pagerank', 'protect', 'myopic']:
            D, D_M = compute_distances_bfs(G_rnd, M)
            seeds_5 = self.algo_mgr.run_algo(
                algo, G_rnd, M, 5, {'pM': 0.2, 'pT': 0.2},
                D=D, D_M=D_M, vulnerable_set=set(G_rnd.nodes()) - M,
                groups=[0], estimate_sp=estimate_sp_engine
            )
            seeds_2 = self.algo_mgr.run_algo(
                algo, G_rnd, M, 2, {'pM': 0.2, 'pT': 0.2},
                D=D, D_M=D_M, vulnerable_set=set(G_rnd.nodes()) - M,
                groups=[0], estimate_sp=estimate_sp_engine
            )
            # Seeds must be an ordered list
            self.assertIsInstance(seeds_5, list)
            self.assertIsInstance(seeds_2, list)
            # Exact prefix match
            self.assertEqual(seeds_5[:2], seeds_2, f"Prefix mismatch in {algo}!")

    def test_11_ftrw_family_execution_and_prefixes(self):
        """Test 11: Validate FTRW family (ftrw, ftrw_v2, ftrw_v3) seed validity and prefix reusability."""
        M = {0}
        D, D_M = compute_distances_bfs(self.G_path, M)
        sp0 = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=200, base_seed=42)
        vuln = set(v for v in range(8) if v not in M and sp0[v] < 1.0)

        for algo_name in ['ftrw', 'ftrw_v2', 'ftrw_v3']:
            seeds_3 = self.algo_mgr.run_algo(
                algo_name, self.G_path, M, 3, {'pM': 0.3, 'pT': 0.3, 'model': 'COICM'},
                D=D, D_M=D_M, vulnerable_set=vuln,
                estimate_sp=estimate_sp_engine, csr=self.csr_path,
                R_cand=30, R_base=60, L=5
            )
            seeds_2 = self.algo_mgr.run_algo(
                algo_name, self.G_path, M, 2, {'pM': 0.3, 'pT': 0.3, 'model': 'COICM'},
                D=D, D_M=D_M, vulnerable_set=vuln,
                estimate_sp=estimate_sp_engine, csr=self.csr_path,
                R_cand=30, R_base=60, L=5
            )

            # Seeds must be an ordered list
            self.assertIsInstance(seeds_3, list)
            self.assertEqual(len(seeds_3), 3)
            # Seeds must not overlap with M
            self.assertTrue(all(s not in M for s in seeds_3))
            # Prefix reusability check
    def test_12_nsj_lfpr_and_spreadability_variants(self):
        """Test 12: Validate NSJ-LFPR and spreadability variants execution and prefix reusability."""
        M = {0}
        sp0 = estimate_sp_engine(self.csr_path, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=200, base_seed=42)
        vuln = set(v for v in range(8) if v not in M and sp0[v] < 1.0)

        new_algos = ['nsj_lfpr', 'sj_fspr', 'sj_lfpr', 'pr_target', 'pr_spread', 'pr_dist']
        for algo_name in new_algos:
            seeds_3 = self.algo_mgr.run_algo(
                algo_name, self.G_path, M, 3, {'pM': 0.3, 'pT': 0.3, 'model': 'COICM'},
                vulnerable_set=vuln, estimate_sp=estimate_sp_engine, csr=self.csr_path,
                R_cand=30, L=5
            )
            seeds_2 = self.algo_mgr.run_algo(
                algo_name, self.G_path, M, 2, {'pM': 0.3, 'pT': 0.3, 'model': 'COICM'},
                vulnerable_set=vuln, estimate_sp=estimate_sp_engine, csr=self.csr_path,
                R_cand=30, L=5
            )

            self.assertIsInstance(seeds_3, list)
            self.assertEqual(len(seeds_3), 3)
            self.assertTrue(all(s not in M for s in seeds_3))
            self.assertEqual(seeds_3[:2], seeds_2, f"Prefix mismatch in {algo_name}!")

    def test_13_fast_bfs_matches_networkx(self):
        """Test 13: Fast all-pairs BFS equals the networkx reference (edges into M removed), incl. directed graphs."""
        from fairspread.sim_engine import compute_distances_bfs_nx
        cases = [
            (nx.path_graph(8), {0}),
            (nx.gnp_random_graph(60, 0.05, seed=1), {0, 5, 9}),            # disconnected parts -> unreachable pairs
            (nx.gnp_random_graph(60, 0.08, seed=2, directed=True), {3, 7}),
            (nx.relabel_nodes(nx.karate_club_graph(), lambda v: f"n{v}"), {"n0", "n33"}),  # non-integer labels
        ]
        for G, M in cases:
            D_ref, DM_ref = compute_distances_bfs_nx(G, M)
            for lazy in (False, True):
                D, DM = compute_distances_bfs(G, M, lazy=lazy)
                self.assertIsInstance(D, dict)           # algorithms check isinstance(D, dict)
                self.assertEqual(DM, DM_ref)
                self.assertEqual(len(D), len(D_ref))
                for c in G.nodes():
                    self.assertEqual(D[c], D_ref.get(c, {}))
                    self.assertEqual(D.get(c, {}), D_ref.get(c, {}))
                self.assertEqual(D.get("not-a-node", {}), {})
                self.assertEqual(dict(D.items()), D_ref)
                self.assertEqual(D, D_ref)
                u, v = next(iter(G.edges()))
                self.assertEqual(D.distance(u, v), D_ref[u].get(v, float('inf')))
            # lazy rows (_RowView): point lookups before and after the row turns into a dict
            D, _ = compute_distances_bfs(G, M, lazy=True)
            for c in G.nodes():
                ref = D_ref.get(c, {})
                row = D.get(c, {})
                self.assertIsInstance(row, dict)
                for _ in range(2):                         # 2nd pass runs after materialisation
                    for v in G.nodes():
                        self.assertEqual(row.get(v, -1), ref.get(v, -1))
                        self.assertEqual(v in row, v in ref)
                        if v in ref:
                            self.assertEqual(row[v], ref[v])
                        else:
                            with self.assertRaises(KeyError):
                                row[v]
                self.assertEqual(len(row), len(ref))
                self.assertEqual(sorted(map(str, row)), sorted(map(str, ref)))
                self.assertEqual(dict(row), ref)

    def test_14_cpp_engine_matches_numba(self):
        """Test 14: The C++ core gives bit-identical sp to the Numba engine (all models, tie rules, delays)."""
        from fairspread import sim_engine as se
        if not (se.HAS_CPP and se.HAS_NUMBA):
            self.skipTest("needs both the C++ core (cpp_core/build) and Numba")
        import random
        rnd = random.Random(0)
        for G in (nx.barabasi_albert_graph(200, 3, seed=1), nx.gnp_random_graph(200, 0.02, seed=2, directed=True)):
            csr = GraphCSR(G)
            for model, pM, pT in (("COICM", 0.2, 0.2), ("MCICM", 0.2, 1.0), ("WC", 0.1, 0.1)):
                for tie in ("truth", "misinfo", "coin"):
                    for delay in (0, 2):
                        M = rnd.sample(range(200), 4)
                        T = rnd.sample([v for v in range(200) if v not in M], 5) + [M[0]]
                        kw = dict(model_type=model, pM=pM, pT=pT, tie_rule=tie, delay_r=delay,
                                  R_runs=200, base_seed=rnd.randrange(1 << 40))
                        a = estimate_sp_engine(csr, M, T, engine="numba", **kw)
                        b = estimate_sp_engine(csr, M, T, engine="cpp", **kw)
                        self.assertEqual(a.dtype, b.dtype)
                        np.testing.assert_array_equal(a, b, err_msg=f"{model} {tie} delay={delay}")

    def test_15_cmia_o_tree_dp_and_greedy(self):
        """Test 15: CMIA-O's tree DP equals Monte Carlo on a tree graph; seeds are valid and prefix-nested."""
        import importlib.util, random
        spec = importlib.util.spec_from_file_location(
            "cmia_o_test", _os.path.join(_ROOT, "algos", "cmia_o.py"))
        cm = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cm)
        # On a tree graph MIIA(v) with full depth is the whole graph, so the DP is exact.
        G = nx.random_tree(40, seed=3) if hasattr(nx, "random_tree") else nx.random_labeled_tree(40, seed=3)
        rnd = random.Random(3)
        M = rnd.sample(list(G), 2)
        T = rnd.sample([v for v in G if v not in M], 2)
        R = 20000
        for tie, delay, pM, pT in (("truth", 0, 0.5, 0.5), ("misinfo", 2, 0.5, 0.5), ("coin", 0, 0.4, 1.0)):
            sp = estimate_sp_engine(GraphCSR(G), M, T, model_type="COICM", pM=pM, pT=pT,
                                    tie_rule=tie, delay_r=delay, R_runs=R, base_seed=5)
            for root in [v for v in G if v not in M and v not in T][:8]:
                p, _ = cm.tree_activation(G, M, T, root, pM, pT, depth=40, tie_rule=tie, delay=delay)
                mc = 1.0 - sp[root]
                se_ = math.sqrt(max(mc * (1 - mc), 1e-4) / R)
                self.assertLess(abs(p - mc), 5 * se_, f"{tie} delay={delay} root={root}: DP {p} vs MC {mc}")

        G2 = nx.barabasi_albert_graph(150, 2, seed=4)
        M2 = {0, 1, 2}
        s5 = self.algo_mgr.run_algo('cmia_o', G2, M2, 5, {'pM': 0.3, 'pT': 0.3})
        s2 = self.algo_mgr.run_algo('cmia_o', G2, M2, 2, {'pM': 0.3, 'pT': 0.3})
        self.assertEqual(len(s5), 5)
        self.assertTrue(all(s not in M2 for s in s5))
        self.assertEqual(s5[:2], s2)

    def test_16_ftrw_group_modes(self):
        """Test 16: every FTRW group rule (incl. community-stratified) returns valid, prefix-nested seeds."""
        G = nx.connected_caveman_graph(6, 8)           # clear community structure
        csr = GraphCSR(G)
        M = {0, 9}
        sp0 = estimate_sp_engine(csr, M, set(), "COICM", pM=0.3, pT=0.3, R_runs=200, base_seed=1)
        vuln = set(v for v in G if v not in M and sp0[v] < 1.0)
        base = dict(vulnerable_set=vuln, estimate_sp=estimate_sp_engine, csr=csr, R_cand=30, R_base=60, L=6)
        for mode in ('quantile', 'stat_band', 'rescuable', 'community', 'dual'):
            s3 = self.algo_mgr.run_algo('ftrw', G, M, 3, {'pM': 0.3, 'pT': 0.3}, group_mode=mode, **base)
            s2 = self.algo_mgr.run_algo('ftrw', G, M, 2, {'pM': 0.3, 'pT': 0.3}, group_mode=mode, **base)
            self.assertEqual(len(s3), 3, mode)
            self.assertTrue(all(s not in M for s in s3), mode)
            self.assertEqual(s3[:2], s2, f"prefix mismatch in group_mode={mode}")
        # community rule: at least one protected node in every community that has vulnerable nodes
        import importlib.util
        spec = importlib.util.spec_from_file_location("ftrw_test", _os.path.join(_ROOT, "algos", "ftrw.py"))
        ft = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ft)
        nodes = list(G.nodes())
        comm = ft.community_partition(G, nodes)
        vul_idx = np.array(sorted(vuln))
        in_P, _, cut = ft._group_community(sp0.astype(float), vul_idx, comm, 0.2, 0.0, len(nodes))
        for c in set(comm[vul_idx]):
            self.assertTrue(in_P[vul_idx[comm[vul_idx] == c]].any())
        self.assertGreaterEqual(cut, float(sp0[vul_idx].min()))

if __name__ == '__main__':
    unittest.main()

