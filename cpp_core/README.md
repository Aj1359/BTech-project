# C++ core

A C++17 Monte Carlo engine for the competing cascades, exposed to Python as the
pybind11 module `fair_spread_cpp`. `fairspread/sim_engine.py` uses it automatically
when it is built (`FAIRSPREAD_ENGINE=auto`, the default).

## Build

```bash
pip install pybind11
cmake -S cpp_core -B cpp_core/build -DCMAKE_BUILD_TYPE=Release \
      -Dpybind11_DIR="$(python -m pybind11 --cmakedir)" -DPython_EXECUTABLE="$(which python)"
cmake --build cpp_core/build -j
./cpp_core/build/test_core            # C++ self-test
python tests/test_validation.py       # test 14 compares it with the Numba engine
```

The module lands in `cpp_core/build/` and is found there without installing. Build it
with the same Python that runs the experiments. Parallelism uses `std::thread`, so no
OpenMP is needed (Apple clang works as is).

## Files

| File | Contents |
|---|---|
| `include/cascade.hpp` | One cascade run: a line-by-line port of `sim_engine._simulate_single_icm` (same random-number chain, same order of edge trials and frontier, same tie handling), plus the thread helpers |
| `src/diffusion.cpp` | `estimate_sp_cpp`: runs split over threads, run `r` always seeded from `(base_seed, r)`, so the result does not depend on the thread count; a single-threaded all-pairs BFS (not used by Python) |
| `src/metrics.cpp` | `evaluate_metrics_cpp`: a standalone metric suite used by the C++ test. The pipeline computes metrics in Python from the C++ `sp` instead (definitions differ in places) |
| `src/bindings.cpp` | pybind11 module: `GraphCSR(row_ptr, col_indices, in_degrees, out_degrees)`, `estimate_sp(...)` (returns a float32 numpy array and releases the GIL), `evaluate_metrics(...)`, `compute_distances_bfs(...)` |
| `tests/test_core.cpp` | Path-graph checks (exact probabilities, blocking, thread-count independence) |

## Choosing the engine

```bash
FAIRSPREAD_ENGINE=numba python run_experiments.py ...   # or cpp / auto
python run_experiments.py --engine cpp ...
FAIRSPREAD_CPP_THREADS=4 python run_experiments.py ...  # default: all cores
```

For the same arguments both engines return bit-identical `sp`, so the choice only
changes speed (1.4–16× faster with C++ on the five networks; see the main README).
