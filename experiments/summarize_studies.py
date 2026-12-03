"""
Tables and figures for the studies in experiments/ (works on partial results, so it
can be run while a study is still going).

    python experiments/summarize_studies.py                 # every study found
    python experiments/summarize_studies.py ftrw_ablation   # one study
    python experiments/summarize_studies.py --root DIR      # studies under DIR

Writes, per study folder: summary.md (the tables, which are also the table view of
each figure) and PNG figures.
"""
import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                         # noqa: E402
from matplotlib.ticker import MaxNLocator                               # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.join(os.path.dirname(HERE), "results", "studies")

# Chart styling: validated categorical slots (light surface), text inks, hairline chrome
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "text.color": INK, "axes.labelcolor": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 160,
})


# ── helpers ─────────────────────────────────────────────────────────────────

def load_jsonl(path):
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except ValueError:
                    pass
    return out


def mean_ci(xs):
    """Mean and half-width of a 95% normal-approximation interval."""
    xs = [x for x in xs if x is not None and not (isinstance(x, float) and math.isnan(x))]
    if not xs:
        return float("nan"), float("nan"), 0
    m = float(np.mean(xs))
    h = 1.96 * float(np.std(xs, ddof=1)) / math.sqrt(len(xs)) if len(xs) > 1 else float("nan")
    return m, h, len(xs)


def fmt(x, nd=3):
    return "–" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def fmt_ci(m, h, nd=3):
    if math.isnan(m):
        return "–"
    return f"{m:+.{nd}f} ± {h:.{nd}f}" if not math.isnan(h) else f"{m:+.{nd}f}"


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def ranks_desc(values):
    """Average ranks (1 = largest); ties share the mean rank."""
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


def dot_whisker(ax, labels, means, halfs, color=SLOTS[0], xlabel=""):
    y = np.arange(len(labels))[::-1]
    ax.axvline(0, color=AXIS, linewidth=1.0, zorder=1)
    for yi, m, h in zip(y, means, halfs):
        if not math.isnan(h):
            ax.plot([m - h, m + h], [yi, yi], color=color, linewidth=2, solid_capstyle="round", zorder=2)
        ax.plot([m], [yi], "o", color=color, markersize=8, markeredgecolor="white", markeredgewidth=2, zorder=3)
        ax.annotate(f"{m:+.3f}", (m, yi), xytext=(0, 8), textcoords="offset points", ha="center",
                    fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, color=INK)
    ax.set_ylim(-0.7, len(labels) - 0.3)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.margins(x=0.15)
    ax.set_xlabel(xlabel)


def line_panel(ax, xs, series, ylabel, title=None, end_labels=True, dodge=0.0):
    """series: list of (name, ys, color). Thin lines, ringed markers, end labels.
    dodge shifts series sideways (in x units) so coinciding points stay visible."""
    n = len(series)
    for i, (name, ys, color) in enumerate(series):
        off = (i - (n - 1) / 2) * dodge
        ax.plot([x + off for x in xs], ys, color=color, linewidth=2, solid_joinstyle="round",
                solid_capstyle="round", marker="o", markersize=8, markeredgecolor="white",
                markeredgewidth=2, label=name)
    if end_labels:
        lo, hi = min(xs), max(xs)
        ax.set_xlim(lo - 0.05 * (hi - lo or 1), hi + 0.45 * (hi - lo or 1))   # room for the labels
        ends = sorted(((ys[-1], name) for name, ys, _ in series if not math.isnan(ys[-1])))
        span = (ax.get_ylim()[1] - ax.get_ylim()[0]) or 1.0
        last = -1e9
        for y, name in ends:             # keep end labels apart; leader line if moved
            ly = max(y, last + 0.06 * span)
            ax.annotate(name, (xs[-1], y), xytext=(10, (ly - y) / span * 140), textcoords="offset points",
                        va="center", fontsize=8, color=INK,
                        arrowprops=dict(arrowstyle="-", color=AXIS, linewidth=0.8) if ly != y else None)
            last = ly
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=9, color=INK, loc="left")


# ── FTRW group-rule ablation ────────────────────────────────────────────────

MODES = ["quantile", "stat_band", "rescuable", "community", "dual"]


def summarize_ablation(d):
    recs = load_jsonl(os.path.join(d, "runs.jsonl"))
    if not recs:
        return None
    per = defaultdict(lambda: defaultdict(list))          # setting -> mode -> [final stats per rep]
    zero, rt = defaultdict(list), defaultdict(list)
    for r in recs:
        s = f"{r['network']}|{r['model']}|{r['m_mode']}"
        per[s][r["mode"]].append(r["curve"][-1])
        zero[r["mode"]].append(r["zero_gain"])
        rt[r["mode"]].append(r["runtime"])
    k = recs[0]["k"]
    modes = [m for m in MODES if any(m in v for v in per.values())]
    complete = [s for s in per if all(m in per[s] for m in modes)]

    def avg(s, m, key):
        return float(np.mean([c[key] for c in per[s][m]]))

    rows, wins, rank_sum = [], defaultdict(float), defaultdict(float)
    for s in complete:
        vals = {m: avg(s, m, "maximin") for m in modes}
        best = max(vals.values())
        winners = [m for m in modes if vals[m] == best]
        for m in winners:
            wins[m] += 1.0 / len(winners)
        for m, rk in ranks_desc(vals).items():
            rank_sum[m] += rk
    for m in modes:
        mx = mean_ci([avg(s, m, "maximin") for s in complete])
        b10 = mean_ci([avg(s, m, "bottom10") for s in complete])
        sv = mean_ci([avg(s, m, "saved") for s in complete])
        rows.append([m, fmt(mx[0]), fmt(b10[0]), fmt(sv[0] * 100, 1) + "%", fmt(wins[m], 1),
                     fmt(rank_sum[m] / max(1, len(complete)), 2), fmt(np.mean(zero[m]), 1),
                     fmt(np.mean(rt[m]), 1)])
    t1 = md_table(["rule", f"maximin@{k}", f"lowest-10% mean@{k}", f"saved@{k}", "wins", "mean rank",
                   "zero-gain seeds", "runtime s"], rows)

    rows2, fig_rows = [], []
    for m in modes:
        if m == "quantile":
            continue
        dm = [avg(s, m, "maximin") - avg(s, "quantile", "maximin") for s in complete]
        db = [avg(s, m, "bottom10") - avg(s, "quantile", "bottom10") for s in complete]
        ds = [avg(s, m, "saved") - avg(s, "quantile", "saved") for s in complete]
        a, b, c = mean_ci(dm), mean_ci(db), mean_ci(ds)
        rows2.append([m, fmt_ci(a[0], a[1]), fmt_ci(b[0], b[1]), fmt_ci(c[0] * 100, c[1] * 100, 1),
                      f"{sum(x > 1e-9 for x in dm)}/{sum(x < -1e-9 for x in dm)}"])
        fig_rows.append((m, a, b))
    t2 = md_table(["rule", "Δ maximin", "Δ lowest-10% mean", "Δ saved (pts)", "settings better/worse (maximin)"],
                  rows2)

    noise = []
    for m in modes:
        diffs = [abs(per[s][m][0]["maximin"] - per[s][m][1]["maximin"]) for s in complete if len(per[s][m]) > 1]
        noise.append([m, fmt(np.mean(diffs)) if diffs else "–", len(diffs)])
    t3 = md_table(["rule", "mean abs(rep0 − rep1) maximin", "settings"], noise)

    per_setting = []
    for s in sorted(complete):
        vals = {m: avg(s, m, "maximin") for m in modes}
        best = max(vals.values())
        per_setting.append([s] + [("**" + fmt(vals[m]) + "**") if vals[m] == best else fmt(vals[m]) for m in modes])
    t4 = md_table(["setting"] + modes, per_setting)

    if fig_rows:
        fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.9), sharey=True)
        labels = [m for m, _, _ in fig_rows]
        dot_whisker(axes[0], labels, [a[0] for _, a, _ in fig_rows], [a[1] for _, a, _ in fig_rows],
                    xlabel=f"Δ maximin sp at k={k} vs quantile rule")
        dot_whisker(axes[1], labels, [b[0] for _, _, b in fig_rows], [b[1] for _, _, b in fig_rows],
                    xlabel=f"Δ mean sp of lowest 10% at k={k} vs quantile rule")
        fig.suptitle(f"FTRW group rules vs the quantile rule — mean over {len(complete)} settings, 95% CI",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "ablation_vs_quantile.png"))
        plt.close(fig)

    text = [f"# FTRW group-rule ablation\n",
            f"{len(recs)} runs, {len(complete)} settings with all {len(modes)} rules "
            f"(network × model × M placement), budget k = {k}, values averaged over replicates.\n",
            "## Per rule\n", t1,
            "\nwins: settings where the rule has the highest maximin (ties split). zero-gain seeds: "
            "added seeds that did not raise maximin (out of k).\n",
            "## Paired difference from the quantile rule (mean ± 95% CI over settings)\n", t2,
            "\n## Selection noise between replicates\n", t3,
            f"\n## Maximin at k={k} per setting (best in bold)\n", t4, "\n",
            "Figure: ablation_vs_quantile.png\n"]
    return "\n".join(text)


# ── FTRW parameter tuning ───────────────────────────────────────────────────

def summarize_tuning(d):
    tr = load_jsonl(os.path.join(d, "train.jsonl"))
    te = load_jsonl(os.path.join(d, "heldout.jsonl"))
    if not tr:
        return None
    by_cfg = defaultdict(list)
    cfg_of = {}
    for r in tr:
        by_cfg[r["cfg_id"]].append(r["score"])
        cfg_of[r["cfg_id"]] = r["cfg"]
    n_set = max(len(v) for v in by_cfg.values())
    full = {i: float(np.mean(v)) for i, v in by_cfg.items() if len(v) == n_set}
    ranked = sorted(full, key=full.get, reverse=True)
    keys = ["group_mode", "L", "p_frac", "phi_jump", "phi_walk", "eta", "tau", "eps", "gamma", "tail_frac"]
    rows = [[f"cfg{i}" + (" (default)" if i == 0 else ""), fmt(full[i])] + [cfg_of[i].get(x) for x in keys]
            for i in ranked[:10]]
    if 0 in full and 0 not in ranked[:10]:
        rows.append(["cfg0 (default)", fmt(full[0])] + [cfg_of[0].get(x) for x in keys])
    t1 = md_table(["config", "train score"] + keys, rows)
    out = ["# FTRW parameter tuning\n",
           f"Phase 1: {len(full)} configs fully evaluated on {n_set} training settings. "
           "Score = (maximin + lowest-10% mean) / 2 after the last seed, averaged over settings.\n",
           "## Training ranking (top 10)\n", t1]

    if te:
        h = defaultdict(dict)
        for r in te:
            h[r["cfg_id"]][(r["network"], r["model"], r["m_mode"])] = r
        cfgs = sorted(h)
        common = set.intersection(*(set(v) for v in h.values())) if h else set()
        rows2, fig = [], []
        for i in cfgs:
            recs = [h[i][s] for s in common]
            row = [f"cfg{i}" + (" (default)" if i == 0 else ""),
                   fmt(np.mean([r["score"] for r in recs])), fmt(np.mean([r["maximin"] for r in recs])),
                   fmt(np.mean([r["bottom10"] for r in recs])), fmt(np.mean([r["saved"] for r in recs]) * 100, 1) + "%"]
            if i != 0 and 0 in h:
                dlt = [h[i][s]["score"] - h[0][s]["score"] for s in common]
                m = mean_ci(dlt)
                row += [fmt_ci(m[0], m[1]), f"{sum(x > 1e-9 for x in dlt)}/{sum(x < -1e-9 for x in dlt)}"]
                fig.append((f"cfg{i}", m))
            else:
                row += ["", ""]
            rows2.append(row)
        t2 = md_table(["config", "score", "maximin", "lowest-10% mean", "saved", "Δ score vs default",
                       "settings better/worse"], rows2)
        out += [f"\n## Held-out settings ({len(common)} settings, k = {te[0]['k']})\n", t2]
        if fig:
            f, ax = plt.subplots(figsize=(5.6, 1.5 + 0.5 * len(fig)))
            dot_whisker(ax, [n for n, _ in fig], [m[0] for _, m in fig], [m[1] for _, m in fig],
                        xlabel="Δ score vs default on held-out settings (95% CI)")
            ax.set_title("Tuned FTRW configurations vs the default", fontsize=10, color=INK, loc="left")
            f.tight_layout()
            f.savefig(os.path.join(d, "tuning_heldout.png"))
            plt.close(f)
            out.append("\nFigure: tuning_heldout.png\n")
    return "\n".join(out)


# ── E4 homophily ────────────────────────────────────────────────────────────

KEY_ALGOS_E4 = ["topdegree", "protect", "proposed", "ftrw"]


def summarize_homophily(d):
    recs = [r for r in load_jsonl(os.path.join(d, "runs.jsonl")) if "per_k" in r]
    if not recs:
        return None
    kmax = str(max(int(k) for k in recs[0]["per_k"]))
    hs = sorted({r["h"] for r in recs})
    algos = sorted({r["algo"] for r in recs})
    cell = defaultdict(list)          # (algo, h) -> per-run dicts at kmax
    cell_pl = defaultdict(list)       # (algo, h, placement)
    for r in recs:
        x = r["per_k"][kmax]
        cell[(r["algo"], r["h"])].append(x)
        cell_pl[(r["algo"], r["h"], r["m_mode"])].append(x)

    def m(algo, h, key, pl=None):
        xs = cell_pl[(algo, h, pl)] if pl else cell[(algo, h)]
        return float(np.mean([x[key] for x in xs])) if xs else float("nan")

    out = ["# E4 — homophily sweep\n",
           f"{len(recs)} runs; homophily-BA graphs (minority = group 1), budget k = {kmax}; "
           "values are means over graphs and M placements.\n"]
    for key, title in (("group_gap", "Group gap max S_g − min S_g (lower is fairer)"),
                       ("maximin", "Maximin sp"),
                       ("minority_seed_share", "Share of seeds placed in the minority"),
                       ("saved", "Saved fraction")):
        rows = [[a] + [fmt(m(a, h, key)) for h in hs] for a in algos]
        out += [f"\n## {title}\n", md_table(["algorithm"] + [f"h={h}" for h in hs], rows)]
    pls = sorted({r["m_mode"] for r in recs})
    rows = []
    for a in [x for x in KEY_ALGOS_E4 if x in algos]:
        for pl in pls:
            rows.append([a, pl] + [fmt(m(a, h, "group_gap", pl)) for h in hs])
    out += ["\n## Group gap by M placement (key algorithms)\n", md_table(["algorithm", "placement"] + [f"h={h}" for h in hs], rows)]

    keys = [a for a in KEY_ALGOS_E4 if a in algos]
    if keys and len(hs) > 1:
        fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
        names = {"topdegree": "top degree", "protect": "PROTECT", "proposed": "group-aware PROTECT", "ftrw": "FTRW"}
        for ax, key, lab in ((axes[0], "group_gap", "group gap (lower = fairer)"),
                             (axes[1], "maximin", "maximin sp")):
            series = [(names.get(a, a), [m(a, h, key) for h in hs], SLOTS[KEY_ALGOS_E4.index(a)]) for a in keys]
            line_panel(ax, hs, series, lab, end_labels=(key == "maximin"))
            ax.set_xlabel("homophily h  (0.5 = neutral)")
            ax.set_xticks(hs)
        axes[0].legend(loc="upper left", fontsize=8)
        fig.suptitle(f"E4: fairness vs homophily (k = {kmax}, mean over graphs and placements)",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "homophily.png"))
        plt.close(fig)
        out.append("\nFigure: homophily.png\n")
    return "\n".join(out)


# ── E11 detection delay ─────────────────────────────────────────────────────

def summarize_delay(d):
    recs = load_jsonl(os.path.join(d, "runs.jsonl"))
    if not recs:
        return None
    kmax = str(max(int(k) for k in recs[0]["variants"]["oblivious"]["per_k"]))
    algos = list(dict.fromkeys(r["algo"] for r in recs))
    conds = sorted({(r["r"], r["tie"]) for r in recs}, key=lambda c: (c[1] != "truth", c[1], c[0]))
    val = defaultdict(list)          # (algo, r, tie, variant, key) -> values over settings
    for r in recs:
        for vname, v in r["variants"].items():
            for key in ("maximin", "bottom10", "saved"):
                val[(r["algo"], r["r"], r["tie"], vname, key)].append(v["per_k"][kmax][key])
    out = ["# E11 — detection delay and tie rule\n",
           f"{len(recs)} records, budget k = {kmax}. Head start = max(0, r − 1) steps for misinformation.\n"]

    truth = sorted(r for r, t in conds if t == "truth")
    rows = []
    for a in algos:
        rows.append([a] + [fmt(np.mean(val[(a, r, "truth", "oblivious", "saved")]) * 100, 1) + "%"
                           if val[(a, r, "truth", "oblivious", "saved")] else "–" for r in truth])
    out += ["\n## Saved fraction of the usual (oblivious) selection, truth wins ties\n",
            md_table(["algorithm"] + [f"r={r} (head start {max(0, r - 1)})" for r in truth], rows)]

    rows = []
    for a in algos:
        for (r, t) in conds:
            if (r, t) == (0, "truth") or not val[(a, r, t, "aware", "saved")]:
                continue
            ds = [x - y for x, y in zip(val[(a, r, t, "aware", "saved")], val[(a, r, t, "oblivious", "saved")])]
            dm = [x - y for x, y in zip(val[(a, r, t, "aware", "maximin")], val[(a, r, t, "oblivious", "maximin")])]
            db = [x - y for x, y in zip(val[(a, r, t, "aware", "bottom10")], val[(a, r, t, "oblivious", "bottom10")])]
            s, mm, bb = mean_ci(ds), mean_ci(dm), mean_ci(db)
            rows.append([a, f"r={r}, {t}", fmt_ci(s[0] * 100, s[1] * 100, 1), fmt_ci(mm[0], mm[1]),
                         fmt_ci(bb[0], bb[1]), f"{sum(x > 1e-9 for x in ds)}/{sum(x < -1e-9 for x in ds)}"])
    out += ["\n## Delay-aware minus delay-oblivious selection (mean ± 95% CI over settings)\n",
            md_table(["algorithm", "condition", "Δ saved (pts)", "Δ maximin", "Δ lowest-10% mean",
                      "settings better/worse (saved)"], rows)]

    rows = []
    for a in algos:
        row = [a]
        for t in ("truth", "coin", "misinfo"):
            xs = val[(a, 0, t, "oblivious", "saved")]
            row.append(fmt(np.mean(xs) * 100, 1) + "%" if xs else "–")
        rows.append(row)
    out += ["\n## Tie rule at r = 0 (oblivious selection, saved fraction)\n",
            md_table(["algorithm", "truth wins", "coin flip", "misinformation wins"], rows)]

    aware_algos = [a for a in algos if val[(a, truth[-1], "truth", "aware", "saved")]] if truth else []
    if aware_algos and len(truth) > 1:
        n = len(aware_algos)
        cols = min(n, 3)
        rws = int(math.ceil(n / cols))
        fig, axes = plt.subplots(rws, cols, figsize=(3.2 * cols, 2.6 * rws), sharey=True, squeeze=False)
        hs = [max(0, r - 1) for r in truth]
        for ax, a in zip(axes.flat, aware_algos):
            series = [("oblivious", [np.mean(val[(a, r, "truth", "oblivious", "saved")]) * 100 for r in truth], SLOTS[0]),
                      ("aware", [np.mean(val[(a, r, "truth", "aware", "saved")]) * 100 for r in truth], SLOTS[1])]
            line_panel(ax, hs, series, "saved %", title=a, end_labels=False, dodge=0.12)
            ax.set_xticks(hs)
            ax.set_xlabel("head start (steps)")
        for ax in list(axes.flat)[n:]:
            ax.set_visible(False)
        axes.flat[0].legend(loc="upper right", fontsize=8)
        fig.suptitle(f"E11: saved fraction vs misinformation head start (k = {kmax}, truth wins ties)",
                     fontsize=10, color=INK, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(os.path.join(d, "detection_delay.png"))
        plt.close(fig)
        out.append("\nFigure: detection_delay.png\n")
    return "\n".join(out)


STUDIES = {"ftrw_ablation": summarize_ablation, "ftrw_tuning": summarize_tuning,
           "homophily": summarize_homophily, "detection_delay": summarize_delay}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("studies", nargs="*", default=list(STUDIES))
    ap.add_argument("--root", default=DEFAULT_ROOT)
    a = ap.parse_args()
    for name in a.studies:
        for folder in (name, name + "_quick"):
            d = os.path.join(a.root, folder)
            if not os.path.isdir(d):
                continue
            text = STUDIES[name](d)
            if text is None:
                print(f"{folder}: no results yet")
                continue
            with open(os.path.join(d, "summary.md"), "w") as f:
                f.write(text)
            print(f"{folder}: wrote {os.path.join(d, 'summary.md')}")


if __name__ == "__main__":
    main()
