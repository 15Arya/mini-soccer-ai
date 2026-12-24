"""Train on fresh seeds, compare the players and draw the figure. About 2 minutes on 8 cores."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import multiprocessing as mp
from pathlib import Path

import numpy as np

from soccer.brains import Learned, Rules, Search
from soccer.learn import dataset, train
from soccer.sim import Matches

OUT = Path(__file__).parent / "results"
SEEDS = (10, 11, 12, 13)            # not used while the project was being designed


def teach(seed):
    return train(seed=seed)


def play(job):
    name, a, b, matches, seed, swap = job
    m = Matches([b, a] if swap else [a, b], matches, seed)
    s = m.play(120)
    return name, (s[:, ::-1] if swap else s), m.count[int(swap)]


def accuracy(job):
    """Predicted against real success on matches the models never saw."""
    model, seed = job
    m = Matches([Learned(model, 0.15), Rules(0.3)], 100, 5000 + seed, record=True)
    m.play(120)
    kind, feat, worked, _, _ = dataset(m)[0]
    return [(model.action[k](feat[kind == k]), worked[kind == k]) for k in range(3)]


def main():
    OUT.mkdir(exist_ok=True)
    with mp.Pool(min(8, mp.cpu_count())) as pool:
        stages = pool.map(teach, SEEDS, chunksize=1)
        stages[0][-1].save(Path(__file__).parent / "model.npz")
        jobs = []
        for i, st in enumerate(stages):
            for swap in (0, 1):
                seed = 9000 + 10 * i + swap
                jobs.append(("search v learned", Search(st[-1]), Learned(st[-1]), 40, seed, swap))
                jobs.append(("search v rules", Search(st[-1]), Rules(), 10, seed, swap))
                jobs += [(f"learned (round {r}) v rules", Learned(m), Rules(), 100, seed, swap) for r, m in enumerate(st)]
        jobs.sort(key=lambda j: -j[3] * (30 if "search" in j[0] else 1))
        got = pool.map(play, jobs, chunksize=1)
        checks = pool.map(accuracy, [(st[-1], s) for st, s in zip(stages, SEEDS)])
    lines = ["Average over 4 separately trained models; each pair plays both ends. Matches last 2 minutes.", "",
             "| Match | Played | Goals for | Goals against | Won | Drew | Lost | Goal difference | Shots | Passes completed |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    names = [f"learned (round {r}) v rules" for r in range(4)] + ["search v rules", "search v learned"]
    for name in names:
        s = np.concatenate([g[1] for g in got if g[0] == name])
        c, d = sum(g[2] for g in got if g[0] == name), s[:, 0] - s[:, 1]
        lines.append(f"| {name} | {len(s)} | {s[:, 0].mean():.2f} | {s[:, 1].mean():.2f} | {(d > 0).mean():.0%} | "
                     f"{(d == 0).mean():.0%} | {(d < 0).mean():.0%} | {d.mean():+.2f} ± {d.std(ddof=1) / len(d) ** .5:.2f} | "
                     f"{c[0, 0] / len(s):.0f} | {c[1, 1] / c[1, 0]:.0%} |")
    lines += ["", "± is one standard error. Round 0 learned only from the hand-written players.", "",
              "| Model | Actions checked | Really worked | Average gap between predicted and real rate |", "|---|---|---|---|"]
    curves = []
    for k, name in enumerate(("shot", "pass", "dribble")):
        p, y = (np.concatenate([c[k][j] for c in checks]) for j in (0, 1))
        parts = np.array_split(p.argsort(), 10)
        x, z = np.array([p[i].mean() for i in parts]), np.array([y[i].mean() for i in parts])
        curves.append((name, x, z))
        lines.append(f"| {name} | {len(p):,} | {y.mean():.1%} | {np.abs(x - z).mean():.1%} |")
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(5, 4.4))
    ax.plot([0, 1], [0, 1], color="#999", lw=1, ls="--")
    for (name, x, z), c, mark in zip(curves, ("#c8553d", "#1f6f78", "#d98e04"), "os^"):
        ax.plot(x, z, color=c, marker=mark, label=name)
    ax.set(xlabel="Predicted chance of success", ylabel="How often it really worked", title="Predictions on unseen matches")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "accuracy.png", dpi=150)


if __name__ == "__main__":
    main()
