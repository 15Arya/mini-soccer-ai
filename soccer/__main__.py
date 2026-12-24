"""Command line:
  python -m soccer train                      learn from scratch and save model.npz (about 25 s)
  python -m soccer match learned rules        play 100 matches and print the result
  python -m soccer replay search learned      film one match as replay.html
Players: rules, learned, search. Search is slow; use --matches 20 or so.
"""
import argparse
import json
from pathlib import Path

from .brains import Learned, Rules, Search
from .learn import Models, train
from .sim import Matches


def main():
    p = argparse.ArgumentParser(prog="python -m soccer", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("job", choices=("train", "match", "replay"))
    p.add_argument("players", nargs="*", default=["learned", "rules"])
    p.add_argument("--model", default="model.npz")
    p.add_argument("--matches", type=int, default=100)
    p.add_argument("--seconds", type=int, default=120)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="replay.html")
    a = p.parse_args()
    if a.job == "train":
        train(seed=a.seed, report=lambda r, _: print("finished round", r, flush=True))[-1].save(a.model)
        print("saved", a.model)
        return
    if len(a.players) != 2 or set(a.players) - {"rules", "learned", "search"}:
        p.error("give two players, each one of: rules, learned, search")
    if set(a.players) != {"rules"} and not Path(a.model).exists():
        p.error(f"{a.model} not found; run `python -m soccer train` first")
    make = {"rules": Rules, "learned": lambda: Learned(Models.load(a.model)),
            "search": lambda: Search(Models.load(a.model))}
    film = a.job == "replay"
    m = Matches([make[x]() for x in a.players], 1 if film else a.matches, a.seed)
    s = m.play(a.seconds, film)
    if film:
        page = (Path(__file__).parent / "replay.html").read_text()
        Path(a.out).write_text(page.replace("/*DATA*/null", json.dumps(dict(names=a.players, frames=m.film),
                                                                       separators=(",", ":"))))
        print(f"{a.players[0]} {s[0, 0]} - {s[0, 1]} {a.players[1]}; open {a.out} in a browser")
    else:
        d = s[:, 0] - s[:, 1]
        print(f"{a.players[0]} v {a.players[1]}: average score {s[:, 0].mean():.2f} - {s[:, 1].mean():.2f}, "
              f"won {(d > 0).mean():.0%}, drew {(d == 0).mean():.0%}, lost {(d < 0).mean():.0%}")


if __name__ == "__main__":
    main()
