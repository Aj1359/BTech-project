"""
FTRW parameter tuning: random search on training settings, then the best
configurations and the default configuration compared on held-out settings.

Phase 1 (train): config 0 is the pipeline default (quantile rule, L=25, ...);
configs 1..N are drawn at random from SPACE (fixed seed). Each runs at budget
K_TRAIN on every training setting. Score of a run = (maximin + mean of the lowest
10% of sp) / 2 after the last seed; a config's score is the mean over settings.
Using the lowest-decile mean as well makes the score less noisy than maximin alone.

Phase 2 (held out): the TOP configs by training score and the default run at
budget K_TEST on settings never used in phase 1 (other networks / placements).

Output: results/studies/ftrw_tuning/{train,heldout}.jsonl (resumable).
Summarise with experiments/summarize_studies.py.

    python experiments/ftrw_tuning.py               # full study (N=40)
    python experiments/ftrw_tuning.py --quick       # smoke test
"""
import argparse
import os
import random

from common import STUDY_DIR, Net, ResultStore, Setting, log, saved_fraction, tail_stats

MODES = ["quantile", "stat_band", "rescuable", "community", "dual"]

TRAIN = [("Arenas_email", "COICM", "highdeg"), ("Arenas_email", "COICM", "minority"),
         ("Arenas_email", "MCICM", "random"), ("CA-GrQc", "COICM", "highdeg"),
         ("CA-GrQc", "COICM", "split_prop"), ("CA-HepTh", "COICM", "random")]
HELDOUT = [("Facebook", "COICM", "highdeg"), ("Facebook", "COICM", "random"), ("Facebook", "COICM", "majority"),
           ("Facebook", "MCICM", "highdeg"), ("Facebook", "MCICM", "minority"),
           ("Arenas_email", "COICM", "random"), ("Arenas_email", "COICM", "split_prop"),
           ("Arenas_email", "MCICM", "highdeg"), ("CA-GrQc", "COICM", "minority"),
           ("CA-GrQc", "COICM", "majority"), ("CA-HepTh", "COICM", "highdeg"),
           ("CA-HepTh", "COICM", "split_prop")]

DEFAULT = dict(group_mode="quantile", L=25, p_frac=0.20, phi_jump=0.80, phi_walk=0.70,
               eta=0.7, tau=2.0, eps=0.05, gamma=0.15, tail_frac=0.05)


def sample_config(rng):
    return dict(
        group_mode=rng.choice(MODES),
        L=rng.choice([10, 25, 40]),
        p_frac=round(rng.uniform(0.05, 0.40), 3),
        phi_jump=round(rng.uniform(0.50, 0.95), 3),
        phi_walk=None if rng.random() < 0.25 else round(rng.uniform(0.40, 0.90), 3),
        eta=round(rng.uniform(0.30, 1.00), 3),
        tau=round(rng.uniform(1.0, 4.0), 3),
        eps=round(rng.uniform(0.01, 0.20), 3),
        gamma=round(rng.uniform(0.05, 0.30), 3),
        tail_frac=rng.choice([0.02, 0.05, 0.10]),
    )


def configs(n):
    rng = random.Random(2026)
    return [DEFAULT] + [sample_config(rng) for _ in range(n)]


def score(st):
    return 0.5 * (st["maximin"] + st["bottom10"])


class Settings:
    def __init__(self, R):
        self.R = R
        self.cache = {}

    def get(self, net, model, m_mode):
        key = (net, model, m_mode)
        if key not in self.cache:
            self.cache[key] = Setting(Net.load(net), model, m_mode, R=self.R)
        return self.cache[key]


def run(store, settings, cfg_id, cfg, net, model, m_mode, k, phase):
    key = f"{phase}|cfg{cfg_id}|{net}|{model}|{m_mode}|k{k}|R{settings.R}"
    if store.has(key):
        return store.records[key]
    s = settings.get(net, model, m_mode)
    T, rt = s.select("ftrw", k, **cfg)
    sp = s.sp(T)
    st = tail_stats(sp, s.vuln)
    st["saved"] = saved_fraction(sp, s.sp0, s.vuln)
    rec = dict(phase=phase, cfg_id=cfg_id, cfg=cfg, network=net, model=model, m_mode=m_mode, k=k,
               T=T, runtime=rt, score=score(st), **st)
    store.add(key, rec)
    log(f"  {phase} cfg{cfg_id:<3d} {net}|{model}|{m_mode}: score={rec['score']:.3f} "
        f"maximin={st['maximin']:.3f} b10={st['bottom10']:.3f} rt={rt:.1f}s")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_configs", type=int, default=40)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--k_train", type=int, default=15)
    ap.add_argument("--k_test", type=int, default=25)
    ap.add_argument("--R", type=int, default=1000)
    ap.add_argument("--out", default=os.path.join(STUDY_DIR, "ftrw_tuning"))
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    train, heldout = TRAIN, HELDOUT
    if a.quick:
        a.n_configs, a.top, a.k_train, a.k_test, a.R = 3, 1, 5, 8, 300
        train, heldout = TRAIN[:2], HELDOUT[5:6]
        a.out = a.out + "_quick"

    cfgs = configs(a.n_configs)
    settings = Settings(a.R)
    tr = ResultStore(os.path.join(a.out, "train.jsonl"))
    log(f"phase 1: {len(cfgs)} configs x {len(train)} training settings, k={a.k_train}")
    # loop settings outermost so each setting's baseline / distances are built once
    for net, model, m_mode in train:
        for i, cfg in enumerate(cfgs):
            run(tr, settings, i, cfg, net, model, m_mode, a.k_train, "train")
        settings.cache.clear()

    mean = {i: sum(tr.records[f"train|cfg{i}|{n}|{m}|{p}|k{a.k_train}|R{a.R}"]["score"]
                   for n, m, p in train) / len(train) for i in range(len(cfgs))}
    ranked = sorted(mean, key=mean.get, reverse=True)
    log("training ranking: " + ", ".join(f"cfg{i}={mean[i]:.3f}" for i in ranked[:8]))
    chosen = [0] + [i for i in ranked if i != 0][:a.top]

    te = ResultStore(os.path.join(a.out, "heldout.jsonl"))
    log(f"phase 2: configs {chosen} on {len(heldout)} held-out settings, k={a.k_test}")
    for net, model, m_mode in heldout:
        for i in chosen:
            run(te, settings, i, cfgs[i], net, model, m_mode, a.k_test, "heldout")
        settings.cache.clear()
    log("done")


if __name__ == "__main__":
    main()
