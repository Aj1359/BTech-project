#include "../include/diffusion.hpp"
#include "../include/metrics.hpp"
#include <iostream>
#include <cstdlib>
#include <cmath>

// CHECK() is compiled out in Release builds (NDEBUG), so use a check that always runs.
#define CHECK(cond) do { if (!(cond)) { \
    std::cerr << "CHECK failed: " #cond " at line " << __LINE__ << std::endl; std::exit(1); } } while (0)

using namespace fair_spread;

int main() {
    std::cout << "[Test C++ Core] Running validation on small graph..." << std::endl;

    // Small path graph: 0 -> 1 -> 2 -> 3 -> 4
    GraphCSR g;
    g.num_nodes = 5;
    g.row_ptr = {0, 1, 2, 3, 4, 4};
    g.col_indices = {1, 2, 3, 4};
    g.in_degrees = {0, 1, 1, 1, 1};
    g.out_degrees = {1, 1, 1, 1, 0};

    std::vector<int> M = {0};
    std::vector<int> T = {2};
    std::vector<int> groups = {0, 0, 1, 1, 1};

    std::vector<uint16_t> D_M;
    std::vector<uint16_t> D = compute_distances_bfs(g, M, D_M);
    CHECK(D_M[0] == 0);
    CHECK(D_M[1] == 1);
    CHECK(D_M[2] == 2);

    std::vector<float> sp0 = estimate_sp_cpp(g, M, {}, "COICM", 0.5f, 0.5f, 1.0f, 1.0f, 1.0f, "truth", 0, 1000, 42, 1);
    std::vector<float> spT = estimate_sp_cpp(g, M, T, "COICM", 0.5f, 0.5f, 1.0f, 1.0f, 1.0f, "truth", 0, 1000, 42, 1);

    CHECK(sp0[0] == 0.0f); // M is always infected
    CHECK(spT[2] == 1.0f); // T seed is protected

    // Path graph with p = 0.5: node k (k >= 1) is reached by M with prob 0.5^k when T is absent.
    for (int k = 1; k <= 4; ++k) {
        double expect = 1.0 - std::pow(0.5, k);
        CHECK(std::fabs(sp0[k] - expect) < 0.05);
    }
    // T at node 2 blocks everything downstream of it on a path.
    CHECK(spT[3] == 1.0f && spT[4] == 1.0f);

    // Results do not depend on the thread count.
    std::vector<float> a = estimate_sp_cpp(g, M, T, "COICM", 0.3, 0.3, 1.0, 1.0, 1.0, "coin", 0, 999, 7, 1);
    std::vector<float> b = estimate_sp_cpp(g, M, T, "COICM", 0.3, 0.3, 1.0, 1.0, 1.0, "coin", 0, 999, 7, 5);
    CHECK(a == b);

    std::vector<int> vuln = {1, 2, 3, 4};
    MetricSummary metrics = evaluate_metrics_cpp(
        g, M, T, groups, sp0, vuln, "COICM",
        0.5f, 0.5f, 1.0f, 1.0f, 1.0f, "truth", 0,
        1000, 12345, 1
    );

    CHECK(metrics.maximin_sp >= 0.0f && metrics.maximin_sp <= 1.0f);
    CHECK(metrics.saved_fraction >= 0.0f);
    std::cout << "[Test C++ Core] SUCCESS! maximin_sp=" << metrics.maximin_sp
              << " saved_fraction=" << metrics.saved_fraction << std::endl;
    return 0;
}
