"""
FTRW group-rule ablation: the five protected-set rules of algos/ftrw.py compared on
the same settings and the same random-number streams.

    quantile   worst p_frac share by sp (original rule)
    stat_band  Strategy 1, statistically tied band around the minimum
    rescuable  Strategy 2, stat_band minus pinned / stagnant nodes
    community  Strategy 3, worst nodes within each Louvain community
    dual       Strategy 4, multiplicative-weights persistent weights

For every run the seeds for budget k_max are selected once (FTRW is greedy, so
smaller budgets are prefixes) and sp is evaluated after each added seed
(R_eval runs, common evaluation seed). Recorded per prefix: maximin, mean of the
lowest 5% / 10% of sp, mean sp and saved fraction. "Zero-gain seeds" counts the
added seeds that did not raise maximin (the report's ablation protocol).

Replicates (--reps) change FTRW's own Monte Carlo streams (algo_rng_seed), so the
spread across replicates is the selection noise.

Output: results/studies/ftrw_ablation/runs.jsonl (one line per run; rerunning skips
finished runs). Summarise with experiments/summarize_studies.py.

    python experiments/ftrw_ablation.py                  # full study
    python experiments/ftrw_ablation.py --quick          # small smoke test
"""
import argparse
import os

from common import (DATASETS, PLACEMENTS, STUDY_DIR, Net, ResultStore, Setting, log,
                    saved_fraction, tail_stats)

MODES = ["quantile", "stat_band", "rescuable", "community", "dual"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--networks", nargs="+", default=["Arenas_email", "CA-GrQc", "Facebook", "CA-HepTh"])
    ap.add_argument("--models", nargs="+", default=["COICM", "MCICM"])
    ap.add_argument("--placements", nargs="+", default=PLACEMENTS)
    ap.add_argument("--modes", nargs="+", default=MODES)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--k", type=int, default=25)
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(STUDY_DIR, "ftrw_ablation"))
    ap.add_argument("--quick", action="store_true", help="email, 2 placements, 1 rep, k=10, R=300")
    a = ap.parse_args()
    if a.quick:
        a.networks, a.models, a.placements, a.reps, a.k, a.R = ["Arenas_email"], ["COICM"], ["highdeg", "random"], 1, 10, 300
        a.out = a.out + "_quick"

    store = ResultStore(os.path.join(a.out, "runs.jsonl"))
    mcicm_ok = {d["name"] for d in DATASETS if d["run_mcicm"]}
    for net_name in a.networks:
        net = None
        for model in a.models:
            if model == "MCICM" and net_name not in mcicm_ok:
                continue
            for m_mode in a.placements:
                setting = None
                for rep in range(a.reps):
                    for mode in a.modes:
                        key = f"{net_name}|{model}|{m_mode}|{mode}|rep{rep}|k{a.k}|R{a.R}"
                        if store.has(key):
                            continue
                        if setting is None:
                            net = net or Net.load(net_name)
                            setting = Setting(net, model, m_mode, R=a.R)
                            log(f"{setting.key}: |V_vul|={len(setting.vuln)}")
                        T, rt = setting.select("ftrw", a.k, group_mode=mode, algo_rng_seed=42 + 1000 * rep)
                        curve = []
                        for j in range(len(T) + 1):
                            sp = setting.sp(T[:j])
                            st = tail_stats(sp, setting.vuln)
                            st["saved"] = saved_fraction(sp, setting.sp0, setting.vuln)
                            curve.append(st)
                        zero_gain = sum(1 for j in range(1, len(curve))
                                        if curve[j]["maximin"] <= curve[j - 1]["maximin"])
                        store.add(key, dict(network=net_name, model=model, m_mode=m_mode, mode=mode, rep=rep,
                                            k=a.k, R=a.R, T=T, runtime=rt, curve=curve, zero_gain=zero_gain,
                                            n_vuln=len(setting.vuln)))
                        last = curve[-1]
                        log(f"  {mode:10s} rep{rep} maximin={last['maximin']:.3f} b10={last['bottom10']:.3f} "
                            f"saved={last['saved'] * 100:.1f}% zero-gain={zero_gain} rt={rt:.1f}s")
    log("done")


if __name__ == "__main__":
    main()
