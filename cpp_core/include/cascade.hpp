#pragma once
// One competitive-cascade run, shared by diffusion.cpp and metrics.cpp.
//
// This is a line-by-line port of fairspread/sim_engine.py::_simulate_single_icm
// (the Numba engine): same random-number chain, same order of edge trials, same
// frontier order and same tie handling. Given the same per-run seed it produces
// the same final states, so estimate_sp from C++ and from Numba agree exactly.

#include "diffusion.hpp"
#include <algorithm>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace fair_spread {

// Chained SplitMix64, matching sim_engine._rng_float:
//   state <- mix(state + golden); value = (state >> 40) / 2^24
struct ChainRNG {
    uint64_t s;
    explicit ChainRNG(uint64_t seed) : s(seed) {}
    inline double next_double() {
        uint64_t z = s + 0x9e3779b97f4a7c15ULL;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        s = z ^ (z >> 31);
        return static_cast<double>((s >> 40) & 0xFFFFFFULL) / 16777216.0;
    }
};

enum TieMode : int { TIE_TRUTH = 0, TIE_MISINFO = 1, TIE_COIN = 2 };

inline int tie_mode_from(const std::string& rule) {
    if (rule == "truth") return TIE_TRUTH;
    if (rule == "misinfo") return TIE_MISINFO;
    return TIE_COIN;
}

inline bool is_weighted_cascade(const std::string& model_type) {
    return model_type == "WeightedCascade" || model_type == "WC";
}

// Per-worker scratch space, reused across runs.
struct CascadeScratch {
    std::vector<int8_t> state;
    std::vector<int16_t> time_step;
    std::vector<int> frontier_pos, frontier_neg, new_pos, new_neg;
    std::vector<int> neg_mark;  // neg_mark[v] == stamp  <=>  v is in new_neg this step
    int stamp = 0;
    explicit CascadeScratch(int n) : state(n), time_step(n), neg_mark(n, 0) {}
};

inline void simulate_cascade(
    const GraphCSR& g,
    const std::vector<int>& M_seeds,
    const std::vector<int>& T_seeds,
    bool is_wc, double pM, double pT, double c_T, double c_M,
    int tie_mode, int delay_r, uint64_t seed,
    CascadeScratch& w
) {
    const int n = g.num_nodes;
    std::vector<int8_t>& state = w.state;
    std::vector<int16_t>& ts = w.time_step;
    std::fill(state.begin(), state.end(), 0);
    std::fill(ts.begin(), ts.end(), 32767);

    for (int m : M_seeds) { state[m] = -1; ts[m] = 0; }
    w.frontier_pos.clear();
    w.frontier_neg.assign(M_seeds.begin(), M_seeds.end());

    if (delay_r == 0) {
        for (int t : T_seeds) {
            if (state[t] != -1) { state[t] = 1; ts[t] = 0; w.frontier_pos.push_back(t); }
        }
    }

    ChainRNG rng(seed);
    int step = 0;
    const int max_steps = n + 10;

    while ((!w.frontier_pos.empty() || !w.frontier_neg.empty() || step < delay_r) && step < max_steps) {
        ++step;
        if (step == delay_r && delay_r > 0) {
            for (int t : T_seeds) {
                if (state[t] == 0) { state[t] = 1; ts[t] = static_cast<int16_t>(step); w.frontier_pos.push_back(t); }
            }
        }

        w.new_pos.clear();
        w.new_neg.clear();

        for (int u : w.frontier_pos) {
            for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                int v = g.col_indices[e];
                if (state[v] == 0) {
                    double prob = is_wc ? std::min(1.0, c_T / std::max(1, g.in_degrees[v])) : pT;
                    if (rng.next_double() < prob) w.new_pos.push_back(v);
                }
            }
        }
        for (int u : w.frontier_neg) {
            for (int e = g.row_ptr[u]; e < g.row_ptr[u + 1]; ++e) {
                int v = g.col_indices[e];
                if (state[v] == 0) {
                    double prob = is_wc ? std::min(1.0, c_M / std::max(1, g.in_degrees[v])) : pM;
                    if (rng.next_double() < prob) w.new_neg.push_back(v);
                }
            }
        }

        // Mark this step's misinformation hits (replaces the Numba linear scan).
        if (++w.stamp == 0) { std::fill(w.neg_mark.begin(), w.neg_mark.end(), 0); w.stamp = 1; }
        for (int v : w.new_neg) w.neg_mark[v] = w.stamp;

        w.frontier_pos.clear();
        w.frontier_neg.clear();

        // Truth hits first, in discovery order; a node hit by both goes to the tie rule.
        for (int v : w.new_pos) {
            if (state[v] != 0) continue;  // already taken earlier in this loop
            const bool both = (w.neg_mark[v] == w.stamp);
            bool truth_wins = true;
            if (both) {
                if (tie_mode == TIE_MISINFO) truth_wins = false;
                else if (tie_mode == TIE_COIN) truth_wins = rng.next_double() < 0.5;
            }
            ts[v] = static_cast<int16_t>(step);
            if (truth_wins) { state[v] = 1; w.frontier_pos.push_back(v); }
            else { state[v] = -1; w.frontier_neg.push_back(v); }
        }
        for (int v : w.new_neg) {
            if (state[v] == 0) { state[v] = -1; ts[v] = static_cast<int16_t>(step); w.frontier_neg.push_back(v); }
        }
    }
}

inline int resolve_threads(int requested, int R) {
    int t = requested;
    if (t <= 0) {
        unsigned hw = std::thread::hardware_concurrency();
        t = hw > 0 ? static_cast<int>(hw) : 4;
    }
    return std::max(1, std::min(t, std::max(1, R)));
}

// Runs fn(worker, num_workers) on num_workers threads; worker w handles runs
// r = w, w + num_workers, ...  Each run's RNG depends only on r, so results do
// not depend on the thread count.
template <typename Fn>
inline void run_workers(int num_workers, Fn fn) {
    if (num_workers <= 1) { fn(0, 1); return; }
    std::vector<std::thread> pool;
    pool.reserve(num_workers);
    for (int w = 0; w < num_workers; ++w) pool.emplace_back(fn, w, num_workers);
    for (auto& t : pool) t.join();
}

}  // namespace fair_spread
