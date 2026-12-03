"""
CMIA-O: influence-blocking baseline built on maximum-influence in-arborescences.

Reference
---------
P. Wu and L. Pan, "Scalable influence blocking maximization in social networks
under competitive independent cascade models", Computer Networks 123 (2017).
CMIA-O is their heuristic for the competitive IC model in which both cascades use
the same kind of edge probabilities (our COICM; with pT = 1 it is also run for
MCICM). It has no approximation guarantee.

We could not obtain the full text, so this is a reconstruction from the MIA idea
(Chen et al., KDD 2010) and the paper's abstract. What it does:

1. For every node v, build MIIA(v, theta): the in-arborescence of maximum-probability
   paths into v with probability >= theta. With one edge probability p for every
   edge, path probability is p^length, so MIIA(v) is the BFS in-tree of v up to
   depth h = floor(log theta / log pM). BFS does not continue through a
   misinformation seed (its state is fixed), and trees are capped at
   `mia_max_tree` nodes (nearest first) to bound memory on large graphs.
   Trees that contain no misinformation seed cannot lose a node and are dropped.

2. On each tree the competitive cascade is computed exactly (subtrees are
   disjoint, hence independent). For a node u with children w (its in-neighbours
   in the tree), with a_w^P(t), a_w^N(t) the probability that w turns
   truth / misinformation at step t:
       q_w^P(t) = a_w^P(t-1) pT,  q_w^N(t) = a_w^N(t-1) pM
       f_w(t)   = 1 - sum_{s<=t} (q_w^P(s) + q_w^N(s))      (w has not hit u by t)
       A = prod f_w(t-1), B = prod (f_w(t-1) - q_w^P(t)),
       C = prod (f_w(t-1) - q_w^N(t)), D = prod f_w(t)
   then, with truth winning ties,  a_u^P(t) = A - B,  a_u^N(t) = B - D
   (misinformation wins: a^P = C - D, a^N = A - C; coin: the tie mass A-B-C+D is
   split in half). Misinformation seeds are negative at t = 0. Truth seeds are
   positive at t = tau, where tau = max(0, delay - 1) matches the simulator
   (truth seeds released at step r start spreading in that same step).

3. Greedy: add the node whose selection most reduces sum_v P(v ends misinformed)
   summed over all trees. The gain of making x a truth seed in tree(v) is found by
   recomputing only the path from x to v, using products over x's siblings that
   exclude x (prefix/suffix products), so one pass over a tree costs
   O(size x depth x time steps). After a pick only the trees containing it are
   updated.

CMIA-O maximises the expected number of nodes saved. It is not a fairness method:
it is here as the influence-blocking baseline from the literature.

The selection is greedy, so seeds for budget k are a prefix of seeds for a larger
budget (registered in PREFIX_REUSABLE_ALGOS).

Extra keyword arguments (all optional)
--------------------------------------
mia_theta     path-probability threshold theta (default 0.01)
mia_depth     tree depth; overrides theta when given
mia_max_tree  maximum nodes per tree (default 2000)
"""
import math

import numpy as np

try:
    from numba import njit, prange
except Exception:                       # pure-Python fallback (slow but correct)
    prange = range

    def njit(*args, **kwargs):
        if len(args) == 1 and callable(args[0]):
            return args[0]
        return lambda f: f

TIE_TRUTH, TIE_MISINFO, TIE_COIN = 0, 1, 2


# ── tree construction ───────────────────────────────────────────────────────

@njit
def _bfs_tree(root, in_ptr, in_idx, is_M, depth, cap, mark, stamp, q_node, q_par, q_dep):
    """BFS in-tree of `root` (in-neighbours), up to `depth`, at most `cap` nodes.
    Does not expand misinformation seeds. Fills q_node/q_par (local parent index);
    returns (size, contains_M)."""
    size = 1
    q_node[0] = root
    q_par[0] = -1
    q_dep[0] = 0
    mark[root] = stamp
    has_M = is_M[root]
    head = 0
    while head < size:
        u = q_node[head]
        if q_dep[head] < depth and not is_M[u]:
            for e in range(in_ptr[u], in_ptr[u + 1]):
                w = in_idx[e]
                if mark[w] != stamp:
                    if size >= cap:
                        return size, has_M
                    mark[w] = stamp
                    q_node[size] = w
                    q_par[size] = head
                    q_dep[size] = q_dep[head] + 1
                    if is_M[w]:
                        has_M = True
                    size += 1
        head += 1
    return size, has_M


@njit(parallel=True)
def _tree_sizes(roots, in_ptr, in_idx, is_M, depth, cap, n):
    nr = len(roots)
    sizes = np.zeros(nr, dtype=np.int64)
    n_chunks = min(nr, 64)
    for c in prange(n_chunks):
        mark = np.zeros(n, dtype=np.int32)
        q_node = np.empty(cap, dtype=np.int32)
        q_par = np.empty(cap, dtype=np.int32)
        q_dep = np.empty(cap, dtype=np.int32)
        stamp = 0
        for j in range(c, nr, n_chunks):
            stamp += 1
            sz, has_M = _bfs_tree(roots[j], in_ptr, in_idx, is_M, depth, cap, mark, stamp, q_node, q_par, q_dep)
            sizes[j] = sz if has_M else 0
    return sizes


@njit(parallel=True)
def _fill_trees(roots, ptr, in_ptr, in_idx, is_M, depth, cap, n, t_nodes, t_par):
    nr = len(roots)
    n_chunks = min(nr, 64)
    for c in prange(n_chunks):
        mark = np.zeros(n, dtype=np.int32)
        q_node = np.empty(cap, dtype=np.int32)
        q_par = np.empty(cap, dtype=np.int32)
        q_dep = np.empty(cap, dtype=np.int32)
        stamp = 0
        for j in range(c, nr, n_chunks):
            if ptr[j + 1] == ptr[j]:
                continue
            stamp += 1
            sz, has_M = _bfs_tree(roots[j], in_ptr, in_idx, is_M, depth, cap, mark, stamp, q_node, q_par, q_dep)
            s = ptr[j]
            for i in range(sz):
                t_nodes[s + i] = q_node[i]
                t_par[s + i] = q_par[i]


# ── exact competitive cascade on one tree ───────────────────────────────────

@njit
def _node_dist(kind, F, Bp, Cn, tau, Tm, tie, aP, aN):
    """Activation-time distribution of a node from its children's products.
    kind: 0 normal, 1 truth seed, 2 misinformation seed.
    F[t] = prod f_w(t); Bp[t] = prod (f_w(t-1) - q^P_w(t)); Cn[t] = prod (f_w(t-1) - q^N_w(t))."""
    for t in range(Tm + 1):
        aP[t] = 0.0
        aN[t] = 0.0
    if kind == 2:
        aN[0] = 1.0
        return
    last = Tm if kind == 0 else tau
    for t in range(1, last + 1):
        A = F[t - 1]
        B = Bp[t]
        C = Cn[t]
        Dt = F[t]
        if tie == TIE_TRUTH:
            aP[t] = A - B
            aN[t] = B - Dt
        elif tie == TIE_MISINFO:
            aP[t] = C - Dt
            aN[t] = A - C
        else:
            both = A - B - C + Dt
            aP[t] = C - Dt + 0.5 * both
            aN[t] = B - Dt + 0.5 * both
    if kind == 1:
        aP[tau] += F[tau]           # not yet active at tau -> released as truth


@njit
def _child_factors(aP, aN, pM, pT, Tm, f, b, c):
    """What a child contributes to its parent's products."""
    f[0] = 1.0
    b[0] = 1.0
    c[0] = 1.0
    for t in range(1, Tm + 1):
        qP = aP[t - 1] * pT
        qN = aN[t - 1] * pM
        b[t] = f[t - 1] - qP
        c[t] = f[t - 1] - qN
        f[t] = f[t - 1] - qP - qN


@njit
def _tree_gain(nodes, par, size, kind_of, pM, pT, tau, Tm, tie, sign, gains, ws):
    """Adds sign * (gain of each node in this tree) into gains; returns P(root misinformed)."""
    aP, aN, f, b, c, exF, exB, exC, F, Bp, Cn, cs, ce, nP, nN, nf, nb, nc, pF, pB, pC = ws
    # child ranges (parents are non-decreasing in BFS order)
    for i in range(size):
        cs[i] = 0
        ce[i] = 0
    for i in range(1, size):
        p = par[i]
        if ce[p] == 0:
            cs[p] = i
        ce[p] = i + 1

    # bottom-up DP
    for i in range(size - 1, -1, -1):
        for t in range(Tm + 1):
            F[t] = 1.0
            Bp[t] = 1.0
            Cn[t] = 1.0
        for w in range(cs[i], ce[i]):
            for t in range(Tm + 1):
                F[t] *= f[w, t]
                Bp[t] *= b[w, t]
                Cn[t] *= c[w, t]
        _node_dist(kind_of[nodes[i]], F, Bp, Cn, tau, Tm, tie, aP[i], aN[i])
        _child_factors(aP[i], aN[i], pM, pT, Tm, f[i], b[i], c[i])

    # products over siblings excluding each child (prefix x suffix)
    for p in range(size):
        lo = cs[p]
        hi = ce[p]
        if hi <= lo:
            continue
        for t in range(Tm + 1):
            pF[t] = 1.0
            pB[t] = 1.0
            pC[t] = 1.0
        for w in range(lo, hi):
            for t in range(Tm + 1):
                exF[w, t] = pF[t]
                exB[w, t] = pB[t]
                exC[w, t] = pC[t]
                pF[t] *= f[w, t]
                pB[t] *= b[w, t]
                pC[t] *= c[w, t]
        for t in range(Tm + 1):
            pF[t] = 1.0
            pB[t] = 1.0
            pC[t] = 1.0
        for w in range(hi - 1, lo - 1, -1):
            for t in range(Tm + 1):
                exF[w, t] *= pF[t]
                exB[w, t] *= pB[t]
                exC[w, t] *= pC[t]
                pF[t] *= f[w, t]
                pB[t] *= b[w, t]
                pC[t] *= c[w, t]

    base = 0.0
    for t in range(Tm + 1):
        base += aN[0, t]

    # gain of making node i a truth seed: recompute the path from i to the root
    for i in range(size):
        x = nodes[i]
        if kind_of[x] != 0:
            continue
        # i's own distribution as a truth seed
        for t in range(Tm + 1):
            F[t] = 1.0
            Bp[t] = 1.0
            Cn[t] = 1.0
        for w in range(cs[i], ce[i]):
            for t in range(Tm + 1):
                F[t] *= f[w, t]
                Bp[t] *= b[w, t]
                Cn[t] *= c[w, t]
        _node_dist(1, F, Bp, Cn, tau, Tm, tie, nP, nN)
        cur = i
        stopped = False
        while cur != 0:
            p = par[cur]
            kp = kind_of[nodes[p]]
            if kp == 2 or (kp == 1 and tau == 0):
                stopped = True          # parent's state is fixed: no effect on the root
                break
            _child_factors(nP, nN, pM, pT, Tm, nf, nb, nc)
            for t in range(Tm + 1):
                F[t] = exF[cur, t] * nf[t]
                Bp[t] = exB[cur, t] * nb[t]
                Cn[t] = exC[cur, t] * nc[t]
            _node_dist(kp, F, Bp, Cn, tau, Tm, tie, nP, nN)
            cur = p
        if stopped:
            continue
        new_root = 0.0
        for t in range(Tm + 1):
            new_root += nN[t]
        gains[x] += sign * (base - new_root)
    return base


def _workspace(cap, Tm):
    m = lambda: np.zeros((cap, Tm + 1))
    v = lambda: np.zeros(Tm + 1)
    iv = lambda: np.zeros(cap, dtype=np.int32)
    return (m(), m(), m(), m(), m(), m(), m(), m(), v(), v(), v(), iv(), iv(),
            v(), v(), v(), v(), v(), v(), v(), v())


@njit(parallel=True)
def _accumulate(tree_ids, ptr, t_nodes, t_par, kind_of, pM, pT, tau, Tm, tie, sign, cap, n):
    """sign * gains summed over the listed trees, and the sum of root misinformation probabilities."""
    nt = len(tree_ids)
    n_chunks = max(1, min(nt, 32))
    part = np.zeros((n_chunks, n))
    base = np.zeros(n_chunks)
    for ch in prange(n_chunks):
        ws = (np.zeros((cap, Tm + 1)), np.zeros((cap, Tm + 1)), np.zeros((cap, Tm + 1)),
              np.zeros((cap, Tm + 1)), np.zeros((cap, Tm + 1)), np.zeros((cap, Tm + 1)),
              np.zeros((cap, Tm + 1)), np.zeros((cap, Tm + 1)),
              np.zeros(Tm + 1), np.zeros(Tm + 1), np.zeros(Tm + 1),
              np.zeros(cap, dtype=np.int32), np.zeros(cap, dtype=np.int32),
              np.zeros(Tm + 1), np.zeros(Tm + 1), np.zeros(Tm + 1), np.zeros(Tm + 1), np.zeros(Tm + 1),
              np.zeros(Tm + 1), np.zeros(Tm + 1), np.zeros(Tm + 1))
        g = part[ch]
        for j in range(ch, nt, n_chunks):
            tid = tree_ids[j]
            s = ptr[tid]
            e = ptr[tid + 1]
            base[ch] += _tree_gain(t_nodes[s:e], t_par[s:e], e - s, kind_of, pM, pT, tau, Tm, tie, sign, g, ws)
    out = np.zeros(n)
    for ch in range(n_chunks):
        for v in range(n):
            out[v] += part[ch, v]
    return out, base.sum()


@njit(parallel=True)
def _trees_containing(x, ptr, t_nodes):
    nt = len(ptr) - 1
    hit = np.zeros(nt, dtype=np.bool_)
    for j in prange(nt):
        for i in range(ptr[j], ptr[j + 1]):
            if t_nodes[i] == x:
                hit[j] = True
                break
    return np.nonzero(hit)[0]


# ── public entry point ──────────────────────────────────────────────────────

def _in_adjacency(csr, directed):
    """CSR of in-neighbours (predecessors)."""
    if not directed:
        return csr.row_ptr.astype(np.int64), csr.col_indices.astype(np.int32)
    n = csr.num_nodes
    src = np.repeat(np.arange(n, dtype=np.int32), np.diff(csr.row_ptr))
    dst = csr.col_indices
    order = np.argsort(dst, kind="stable")
    in_idx = src[order].astype(np.int32)
    in_ptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(in_ptr, dst + 1, 1)
    return np.cumsum(in_ptr), in_idx


def tree_depth(pM, theta=0.01, depth=None, max_depth=6):
    if depth is not None:
        return int(depth)
    if pM >= 1.0:
        return max_depth
    if pM <= 0.0:
        return 1
    return int(max(1, min(max_depth, math.floor(math.log(theta) / math.log(pM) + 1e-12))))


def get_seeds(G, M, budget, **kw):
    from fairspread.sim_engine import GraphCSR

    pM = float(kw.get("pM", 0.1))
    pT = float(kw.get("pT", 0.1))
    delay = int(kw.get("delay", 0) or 0)
    tie = {"truth": TIE_TRUTH, "misinfo": TIE_MISINFO}.get(kw.get("tie_rule", "truth"), TIE_COIN)
    theta = float(kw.get("mia_theta", 0.01))
    depth = tree_depth(pM, theta, kw.get("mia_depth"))
    cap = int(kw.get("mia_max_tree", 2000))
    tau = max(0, delay - 1)
    Tm = depth + tau + 1

    csr = kw.get("csr")
    if csr is None or csr.num_nodes != G.number_of_nodes():
        csr = GraphCSR(G)
    n = csr.num_nodes
    to_idx, to_node = csr.node_to_idx, csr.idx_to_node

    is_M = np.zeros(n, dtype=np.bool_)
    for m in M:
        is_M[to_idx[m]] = True
    kind_of = np.zeros(n, dtype=np.int8)          # 0 normal, 1 truth seed, 2 misinformation seed
    kind_of[is_M] = 2

    in_ptr, in_idx = _in_adjacency(csr, G.is_directed())
    roots = np.nonzero(~is_M)[0].astype(np.int32)
    sizes = _tree_sizes(roots, in_ptr, in_idx, is_M, depth, cap, n)
    ptr = np.zeros(len(roots) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    t_nodes = np.empty(ptr[-1], dtype=np.int32)
    t_par = np.empty(ptr[-1], dtype=np.int32)
    _fill_trees(roots, ptr, in_ptr, in_idx, is_M, depth, cap, n, t_nodes, t_par)
    # dropped trees have size 0, so the kept ones are already contiguous
    keep = np.nonzero(sizes)[0]
    ptr_k = np.append(ptr[keep], ptr[-1]).astype(np.int64)
    nodes_k, par_k = t_nodes, t_par

    all_trees = np.arange(len(keep), dtype=np.int64)
    gains = np.zeros(n)
    if len(keep):
        gains, _ = _accumulate(all_trees, ptr_k, nodes_k, par_k, kind_of, pM, pT, tau, Tm, tie, 1.0, cap, n)

    degree = np.diff(csr.row_ptr)
    T = []
    for _ in range(min(budget, n - int(is_M.sum()))):
        avail = kind_of == 0
        score = np.where(avail, gains, -np.inf)
        best = float(score.max())
        if best <= 1e-12:
            # nothing left to block inside the trees: fall back to the highest-degree node
            x = int(np.argmax(np.where(avail, degree, -1)))
        else:
            x = int(np.argmax(score))
        if len(keep):
            touched = _trees_containing(x, ptr_k, nodes_k)
            if len(touched):
                old, _ = _accumulate(touched, ptr_k, nodes_k, par_k, kind_of, pM, pT, tau, Tm, tie, -1.0, cap, n)
                kind_of[x] = 1
                new, _ = _accumulate(touched, ptr_k, nodes_k, par_k, kind_of, pM, pT, tau, Tm, tie, 1.0, cap, n)
                gains += old + new
        kind_of[x] = 1
        T.append(to_node[x])
    return T


def tree_activation(G, M, T, root, pM, pT, depth, tie_rule="truth", delay=0, cap=100000):
    """P(root ends misinformed) on MIIA(root) - for tests. Returns (prob, tree size)."""
    from fairspread.sim_engine import GraphCSR
    csr = GraphCSR(G)
    n = csr.num_nodes
    is_M = np.zeros(n, dtype=np.bool_)
    kind_of = np.zeros(n, dtype=np.int8)
    for m in M:
        is_M[csr.node_to_idx[m]] = True
        kind_of[csr.node_to_idx[m]] = 2
    for t in T:
        kind_of[csr.node_to_idx[t]] = 1
    in_ptr, in_idx = _in_adjacency(csr, G.is_directed())
    roots = np.array([csr.node_to_idx[root]], dtype=np.int32)
    q_node = np.empty(cap, np.int32)
    q_par = np.empty(cap, np.int32)
    q_dep = np.empty(cap, np.int32)
    size, _ = _bfs_tree(roots[0], in_ptr, in_idx, is_M, depth, cap, np.zeros(n, np.int32), 1, q_node, q_par, q_dep)
    tau = max(0, int(delay) - 1)
    Tm = depth + tau + 1
    tie = {"truth": TIE_TRUTH, "misinfo": TIE_MISINFO}.get(tie_rule, TIE_COIN)
    gains = np.zeros(n)
    base = _tree_gain(q_node[:size], q_par[:size], size, kind_of, pM, pT, tau, Tm, tie, 1.0, gains,
                      _workspace(size, Tm))
    return base, size
