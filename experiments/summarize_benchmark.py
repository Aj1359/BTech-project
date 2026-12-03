"""
Summary of the main benchmark (run_experiments.py output): which settings are done,
and how the algorithms rank across them. Works while the benchmark is still running.

    python experiments/summarize_benchmark.py                    # results/
    python experiments/summarize_benchmark.py --results_dir DIR

Writes DIR/benchmark_summary.md and DIR/benchmark_summary.csv (one row per
setting x algorithm at the largest budget).
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NETS = ["Arenas_email", "Facebook", "CA-GrQc", "CA-HepTh", "CA-AstroPh"]
PLACEMENTS = ["highdeg", "random", "majority", "minority", "split_prop"]


def read(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def ranks_desc(values):
    order = sorted(values, key=lambda k: -values[k])
    ranks, i = {}, 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for t in range(i, j + 1):
            ranks[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def find_settings(results_dir):
    """{(model, net, placement, prob): dir} for every setting folder with an M.json."""
    found = {}
    for model in ("COICM", "MCICM"):
        mdir = os.path.join(results_dir, model)
        if not os.path.isdir(mdir):
            continue
        for net in sorted(os.listdir(mdir)):
            ndir = os.path.join(mdir, net)
            for root, _, files in os.walk(ndir):
                if "M.json" in files:
                    rel = os.path.relpath(root, ndir).split(os.sep)
                    placement = rel[0][2:] if rel[0].startswith("m_") else "highdeg"
                    found[(model, net, placement, rel[-1])] = root
    return found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results_dir", default=os.path.join(ROOT, "results"))
    a = ap.parse_args()
    settings = find_settings(a.results_dir)

    done, rows_csv = {}, []
    status = {}
    for key, d in sorted(settings.items()):
        summ = read(os.path.join(d, "summary.json"))
        if summ is None:
            ks = [x for x in os.listdir(d) if x.startswith("k_")]
            status[key[:3]] = f"running/partial ({len(ks)} budgets)" if os.path.exists(os.path.join(d, ".lock")) \
                else f"partial ({len(ks)} budgets)"
            continue
        kmax = max(summ["budgets"])
        met = read(os.path.join(d, f"k_{kmax}", "metrics.json")) or {}
        runtime = defaultdict(float)
        for k in summ["budgets"]:
            for algo, m in (read(os.path.join(d, f"k_{k}", "metrics.json")) or {}).items():
                runtime[algo] += m.get("runtime_select_s", 0.0)
        done[key] = (kmax, met, runtime)
        status[key[:3]] = f"done ({len(met)} algorithms)"
        for algo, m in met.items():
            rows_csv.append(dict(model=key[0], network=key[1], placement=key[2], prob=key[3], k=kmax, algorithm=algo,
                                 maximin=m["maximin_sp"], bottom5=m.get("mean_bottom_5pct"),
                                 sp_p05=m.get("sp_p05"), saved=m["saved_fraction"], group_gap=m["group_gap"],
                                 gini=m["gini"], runtime_s=round(runtime[algo], 2)))

    out = ["# Main benchmark summary\n", f"Results folder: `{a.results_dir}`\n", "## Coverage\n"]
    cov = []
    for model in ("COICM", "MCICM"):
        for net in NETS:
            if model == "MCICM" and net not in ("Facebook", "Arenas_email"):
                continue
            cov.append([model, net] + [status.get((model, net, p), "–") for p in PLACEMENTS])
    out.append(md_table(["model", "network"] + PLACEMENTS, cov))

    if done:
        algos = sorted({al for _, met, _ in done.values() for al in met})
        ranks, wins = defaultdict(list), defaultdict(float)
        vals = defaultdict(lambda: defaultdict(list))
        for key, (kmax, met, runtime) in done.items():
            mx = {al: m["maximin_sp"] for al, m in met.items()}
            for al, rk in ranks_desc(mx).items():
                ranks[al].append(rk)
            best = max(mx.values())
            winners = [al for al in mx if mx[al] == best]
            for al in winners:
                wins[al] += 1.0 / len(winners)
            for al, m in met.items():
                for f, src in (("maximin", "maximin_sp"), ("bottom5", "mean_bottom_5pct"),
                               ("saved", "saved_fraction"), ("gap", "group_gap")):
                    vals[al][f].append(m.get(src, np.nan))
                vals[al]["runtime"].append(runtime[al])
        table = []
        for al in sorted(algos, key=lambda x: np.mean(ranks[x])):
            v = vals[al]
            table.append([al, len(ranks[al]), f"{np.mean(ranks[al]):.2f}", f"{wins[al]:.1f}",
                          f"{np.nanmean(v['maximin']):.3f}", f"{np.nanmean(v['bottom5']):.3f}",
                          f"{np.nanmean(v['saved']) * 100:.1f}%", f"{np.nanmean(v['gap']):.3f}",
                          f"{np.sum(v['runtime']) / 3600:.2f}"])
        out += [f"\n## Ranking over {len(done)} finished settings (largest budget, by maximin sp)\n",
                md_table(["algorithm", "settings", "mean rank", "wins", "maximin", "lowest-5% mean",
                          "saved", "group gap", "selection hours"], table),
                "\nmean rank: 1 = highest maximin in a setting (ties share the mean rank); "
                "wins: settings where it has the highest maximin (ties split).\n"]
        per = []
        for key, (kmax, met, _) in sorted(done.items()):
            top = sorted(met.items(), key=lambda kv: -kv[1]["maximin_sp"])[:3]
            per.append([key[0], key[1], key[2], kmax] + [f"{al} ({m['maximin_sp']:.3f})" for al, m in top])
        out += ["\n## Top three per setting (maximin sp)\n",
                md_table(["model", "network", "placement", "k", "1st", "2nd", "3rd"], per)]

    os.makedirs(a.results_dir, exist_ok=True)
    with open(os.path.join(a.results_dir, "benchmark_summary.md"), "w") as f:
        f.write("\n".join(out) + "\n")
    if rows_csv:
        with open(os.path.join(a.results_dir, "benchmark_summary.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_csv[0]))
            w.writeheader()
            w.writerows(rows_csv)
    print(f"{len(done)} finished settings; wrote {os.path.join(a.results_dir, 'benchmark_summary.md')}")


if __name__ == "__main__":
    main()
