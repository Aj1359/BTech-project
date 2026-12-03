"""
E11 - detection delay and tie rule: how much a late truth campaign costs, and how
much is recovered by selecting seeds for the delay instead of ignoring it.

Delay semantics (progress report, SimulateIC): truth seeds are released at step r
and spread from that same step, so r = 0 and r = 1 behave identically and
misinformation's head start is max(0, r - 1) steps. Conditions run: r in
{0, 2, 3, 4, 5} with truth winning ties, plus misinformation-wins and coin-flip
ties at r = 0 and r = 3.

Two selections per algorithm and condition, both evaluated under the true condition:
  oblivious  selected as if r = 0 and truth wins ties (what the benchmark does)
  aware      selected for the actual condition:
               - Monte Carlo calls use the condition's delay and tie rule
                 (estimate_sp wrapper; ftrw and cmia_o also read delay / tie_rule)
               - distance-rule methods (protect, proposed) get a shifted D_M:
                 truth from c reaches v at step D(c,v) + max(0, r-1), so v is
                 covered iff D(c,v) <= D_M(v) - max(0, r-1) (one less again if
                 misinformation wins ties)
topdegree and pagerank do not use the model; they show the raw cost of delay.

Output: results/studies/detection_delay/runs.jsonl (resumable).
Summarise with experiments/summarize_studies.py.

    python experiments/detection_delay.py            # full study
    python experiments/detection_delay.py --quick    # smoke test
"""
import argparse
import os

from common import (STUDY_DIR, Net, ResultStore, Setting, log, saved_fraction, se, tail_stats)

CONDITIONS = [(0, "truth"), (2, "truth"), (3, "truth"), (4, "truth"), (5, "truth"),
              (0, "misinfo"), (0, "coin"), (3, "misinfo"), (3, "coin")]
AWARE_ALGOS = ["protect", "proposed", "myopic", "cmia_o", "ftrw"]
BASELINES = ["topdegree", "pagerank"]
DISTANCE_RULE = {"protect", "proposed"}
SETTINGS = [("Arenas_email", "COICM"), ("Arenas_email", "MCICM"), ("CA-GrQc", "COICM"),
            ("Facebook", "COICM"), ("CA-HepTh", "COICM")]


def head_start(r):
    return max(0, r - 1)


def aware_estimator(r, tie):
    """estimate_sp_engine with this condition's delay / tie rule unless the caller sets them."""
    def est(*args, **kw):
        kw.setdefault("delay_r", r)
        kw.setdefault("tie_rule", tie)
        return se.estimate_sp_engine(*args, **kw)
    return est


def shifted_DM(D_M, r, tie):
    s = head_start(r) + (1 if tie == "misinfo" else 0)
    return {v: d - s for v, d in D_M.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="+", default=[f"{n}:{m}" for n, m in SETTINGS],
                    help="network:model pairs")
    ap.add_argument("--placements", nargs="+", default=["highdeg", "random"])
    ap.add_argument("--algos", nargs="+", default=AWARE_ALGOS + BASELINES)
    ap.add_argument("--budgets", nargs="+", type=int, default=[10, 25])
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(STUDY_DIR, "detection_delay"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    conditions = CONDITIONS
    if a.quick:
        a.settings, a.placements, a.budgets, a.R = ["Arenas_email:COICM"], ["highdeg"], [5, 10], 300
        a.algos = ["protect", "cmia_o", "ftrw", "topdegree"]
        conditions = [(0, "truth"), (3, "truth"), (0, "misinfo")]
        a.out = a.out + "_quick"

    store = ResultStore(os.path.join(a.out, "runs.jsonl"))
    kmax = max(a.budgets)
    for spec in a.settings:
        net_name, model = spec.split(":")
        net = None
        for pl in a.placements:
            setting = None
            oblivious = {}
            for algo in a.algos:
                for r, tie in conditions:
                    key = f"{net_name}|{model}|{pl}|{algo}|r{r}|{tie}|R{a.R}"
                    if store.has(key):
                        continue
                    if setting is None:
                        net = net or Net.load(net_name)
                        setting = Setting(net, model, pl, R=a.R)
                        log(f"{setting.key}: |V_vul|={len(setting.vuln)}")
                    if algo not in oblivious:
                        oblivious[algo] = setting.select(algo, kmax)
                    variants = {"oblivious": oblivious[algo]}
                    if algo in AWARE_ALGOS and (r, tie) != (0, "truth"):
                        D_M = None
                        if algo in DISTANCE_RULE:
                            D_M = shifted_DM(setting.distances()[1], r, tie)
                        variants["aware"] = setting.select(algo, kmax, delay=r, tie_rule=tie,
                                                           estimate_sp=aware_estimator(r, tie), D_M=D_M)
                    elif algo in AWARE_ALGOS:
                        variants["aware"] = oblivious[algo]          # r = 0, truth: the same selection
                    rec = dict(network=net_name, model=model, m_mode=pl, algo=algo, r=r, tie=tie,
                               head_start=head_start(r), variants={})
                    for name, (T_full, rt) in variants.items():
                        per_k = {}
                        for k in a.budgets:
                            sp = setting.sp(T_full[:k], delay=r, tie_rule=tie)
                            st = tail_stats(sp, setting.vuln)
                            st["saved"] = saved_fraction(sp, setting.sp0, setting.vuln)
                            per_k[str(k)] = st
                        rec["variants"][name] = dict(T=T_full, runtime=rt, per_k=per_k)
                    store.add(key, rec)
                    msg = " ".join(f"{n}: maximin={v['per_k'][str(kmax)]['maximin']:.3f} "
                                   f"saved={v['per_k'][str(kmax)]['saved'] * 100:.1f}%"
                                   for n, v in rec["variants"].items())
                    log(f"  {algo:10s} r={r} tie={tie:7s} {msg}")
    log("done")


if __name__ == "__main__":
    main()
