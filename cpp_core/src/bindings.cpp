#include "../include/diffusion.hpp"
#include "../include/metrics.hpp"
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace fair_spread;

static std::vector<int> to_int_vector(const py::array_t<int32_t, py::array::c_style | py::array::forcecast>& a) {
    return std::vector<int>(a.data(), a.data() + a.size());
}

PYBIND11_MODULE(fair_spread_cpp, m) {
    m.doc() = "C++17 multithreaded core for fair truth-spreader placement";

    py::class_<GraphCSR>(m, "GraphCSR")
        .def(py::init<>())
        .def(py::init([](py::array_t<int32_t, py::array::c_style | py::array::forcecast> row_ptr,
                         py::array_t<int32_t, py::array::c_style | py::array::forcecast> col_indices,
                         py::array_t<int32_t, py::array::c_style | py::array::forcecast> in_degrees,
                         py::array_t<int32_t, py::array::c_style | py::array::forcecast> out_degrees) {
                 GraphCSR g;
                 g.row_ptr = to_int_vector(row_ptr);
                 g.col_indices = to_int_vector(col_indices);
                 g.in_degrees = to_int_vector(in_degrees);
                 g.out_degrees = to_int_vector(out_degrees);
                 g.num_nodes = static_cast<int>(g.row_ptr.size()) - 1;
                 return g;
             }),
             py::arg("row_ptr"), py::arg("col_indices"), py::arg("in_degrees"), py::arg("out_degrees"),
             "Build from CSR arrays (as in fairspread.sim_engine.GraphCSR)")
        .def_readwrite("num_nodes", &GraphCSR::num_nodes)
        .def_readwrite("row_ptr", &GraphCSR::row_ptr)
        .def_readwrite("col_indices", &GraphCSR::col_indices)
        .def_readwrite("in_degrees", &GraphCSR::in_degrees)
        .def_readwrite("out_degrees", &GraphCSR::out_degrees);

    py::class_<MetricSummary>(m, "MetricSummary")
        .def_readonly("maximin_sp", &MetricSummary::maximin_sp)
        .def_readonly("saved_fraction", &MetricSummary::saved_fraction)
        .def_readonly("speed_overall", &MetricSummary::speed_overall)
        .def_readonly("speed_min_over_groups", &MetricSummary::speed_min_over_groups)
        .def_readonly("avg_sp", &MetricSummary::avg_sp)
        .def_readonly("gini", &MetricSummary::gini)
        .def_readonly("consistency", &MetricSummary::consistency)
        .def_readonly("group_saved", &MetricSummary::group_saved)
        .def_readonly("group_gap", &MetricSummary::group_gap)
        .def_readonly("group_ratio", &MetricSummary::group_ratio)
        .def_readonly("outreach", &MetricSummary::outreach)
        .def_readonly("sp_p01", &MetricSummary::sp_p01)
        .def_readonly("sp_median", &MetricSummary::sp_median)
        .def_readonly("sp_hist20", &MetricSummary::sp_hist20);

    m.def("compute_distances_bfs", [](const GraphCSR& graph, const std::vector<int>& M_seeds) {
        std::vector<uint16_t> D_M;
        std::vector<uint16_t> D = compute_distances_bfs(graph, M_seeds, D_M);
        return py::make_tuple(D, D_M);
    }, "Computes BFS shortest paths with incoming edges to M removed");

    m.def("estimate_sp",
        [](const GraphCSR& graph,
           py::array_t<int32_t, py::array::c_style | py::array::forcecast> M_seeds,
           py::array_t<int32_t, py::array::c_style | py::array::forcecast> T_seeds,
           const std::string& model_type, double pM, double pT, double gamma_T,
           double c_T, double c_M, const std::string& tie_rule, int delay_r,
           int R_runs, uint64_t base_seed, int num_threads) {
            std::vector<int> M = to_int_vector(M_seeds), T = to_int_vector(T_seeds);
            for (int v : M) if (v < 0 || v >= graph.num_nodes) throw py::index_error("M seed out of range");
            for (int v : T) if (v < 0 || v >= graph.num_nodes) throw py::index_error("T seed out of range");
            std::vector<float> sp;
            {
                py::gil_scoped_release release;
                sp = estimate_sp_cpp(graph, M, T, model_type, pM, pT, gamma_T, c_T, c_M,
                                     tie_rule, delay_r, R_runs, base_seed, num_threads);
            }
            py::array_t<float> out(sp.size());
            std::copy(sp.begin(), sp.end(), out.mutable_data());
            return out;
        },
        py::arg("graph"),
        py::arg("M_seeds"),
        py::arg("T_seeds"),
        py::arg("model_type") = "COICM",
        py::arg("pM") = 0.1,
        py::arg("pT") = 0.1,
        py::arg("gamma_T") = 1.0,
        py::arg("c_T") = 1.0,
        py::arg("c_M") = 1.0,
        py::arg("tie_rule") = "truth",
        py::arg("delay_r") = 0,
        py::arg("R_runs") = 1000,
        py::arg("base_seed") = 12345ULL,
        py::arg("num_threads") = 0,
        "Monte Carlo save probability sp(v) as a float32 numpy array. Bit-identical to the "
        "Numba engine for the same arguments. num_threads <= 0 uses all hardware threads.");

    m.def("evaluate_metrics", &evaluate_metrics_cpp, py::call_guard<py::gil_scoped_release>(),
        py::arg("graph"),
        py::arg("M_seeds"),
        py::arg("T_seeds"),
        py::arg("group_labels"),
        py::arg("sp0"),
        py::arg("vulnerable_nodes"),
        py::arg("model_type") = "COICM",
        py::arg("pM") = 0.1,
        py::arg("pT") = 0.1,
        py::arg("gamma_T") = 1.0,
        py::arg("c_T") = 1.0,
        py::arg("c_M") = 1.0,
        py::arg("tie_rule") = "truth",
        py::arg("delay_r") = 0,
        py::arg("R_eval") = 10000,
        py::arg("eval_seed") = 54321ULL,
        py::arg("num_threads") = 0,
        "Evaluates the complete suite of experiment metrics on independent simulations");
}
