#include "../include/diffusion.hpp"
#include "../include/cascade.hpp"
#include <algorithm>
#include <queue>
#include <random>
#include <limits>
#include <cmath>

namespace fair_spread {

std::vector<uint16_t> compute_distances_bfs(
    const GraphCSR& graph,
    const std::vector<int>& M_seeds,
    std::vector<uint16_t>& out_D_M
) {
    int n = graph.num_nodes;
    std::vector<uint16_t> D(static_cast<size_t>(n) * n, std::numeric_limits<uint16_t>::max());
    out_D_M.assign(n, std::numeric_limits<uint16_t>::max());

    std::vector<bool> is_M(n, false);
    for (int m : M_seeds) is_M[m] = true;

    // Run BFS from every node on G with incoming edges to M removed
    for (int src = 0; src < n; ++src) {
        std::queue<int> q;
        q.push(src);
        D[static_cast<size_t>(src) * n + src] = 0;

        while (!q.empty()) {
            int u = q.front();
            q.pop();
            uint16_t cur_d = D[static_cast<size_t>(src) * n + u];

            int start_idx = graph.row_ptr[u];
            int end_idx = graph.row_ptr[u + 1];
            for (int e = start_idx; e < end_idx; ++e) {
                int v = graph.col_indices[e];
                // In G', incoming edges of M are removed (cannot enter M)
                if (is_M[v]) continue;

                if (D[static_cast<size_t>(src) * n + v] == std::numeric_limits<uint16_t>::max()) {
                    D[static_cast<size_t>(src) * n + v] = cur_d + 1;
                    q.push(v);
                }
            }
        }
    }

    // Compute D_M[v] = min_{m in M} D[m, v]
    for (int v = 0; v < n; ++v) {
        uint16_t min_d = std::numeric_limits<uint16_t>::max();
        for (int m : M_seeds) {
            uint16_t d = D[static_cast<size_t>(m) * n + v];
            if (d < min_d) min_d = d;
        }
        out_D_M[v] = min_d;
    }

    return D;
}

std::vector<float> estimate_sp_cpp(
    const GraphCSR& graph,
    const std::vector<int>& M_seeds,
    const std::vector<int>& T_seeds,
    const std::string& model_type,
    double pM,
    double pT,
    double gamma_T,
    double c_T,
    double c_M,
    const std::string& tie_rule,
    int delay_r,
    int R_runs,
    uint64_t base_seed,
    int num_threads
) {
    (void)gamma_T;  // accepted for API compatibility; the cascade does not use it
    const int n = graph.num_nodes;
    if (R_runs <= 0) return std::vector<float>(n, 1.0f);
    const bool is_wc = is_weighted_cascade(model_type);
    const int tie_mode = tie_mode_from(tie_rule);
    const int workers = resolve_threads(num_threads, R_runs);

    std::vector<std::vector<int>> partial(workers);
    run_workers(workers, [&](int w, int nw) {
        std::vector<int>& counts = partial[w];
        counts.assign(n, 0);
        CascadeScratch scratch(n);
        for (int r = w; r < R_runs; r += nw) {
            uint64_t seed = base_seed + static_cast<uint64_t>(r) * 1000003ULL;
            simulate_cascade(graph, M_seeds, T_seeds, is_wc, pM, pT, c_T, c_M,
                             tie_mode, delay_r, seed, scratch);
            for (int v = 0; v < n; ++v) counts[v] += (scratch.state[v] == -1);
        }
    });

    std::vector<int> infected(n, 0);
    for (const auto& c : partial)
        for (int v = 0; v < n; ++v) infected[v] += c[v];

    // Same arithmetic as the Numba engine (float64, then stored as float32).
    std::vector<float> sp(n);
    for (int v = 0; v < n; ++v) {
        double val = 1.0 - static_cast<double>(infected[v]) / static_cast<double>(R_runs);
        sp[v] = static_cast<float>(std::min(1.0, std::max(0.0, val)));
    }
    return sp;
}

} // namespace fair_spread
