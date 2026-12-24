"""What the players learn from match data, using logistic and linear regression written in NumPy.

  works    the chance that a shot, pass or dribble succeeds
  place    how good it is to have the ball at a place
  failed   how good (usually bad) things are after an action that failed

"Good" always means the same thing: the next goal within 10 seconds counts +1 if
we score it and -1 if they do, and loses 10% of its worth for every second it takes.
"""
import numpy as np

HORIZON = 100                       # steps: 10 seconds
SOONER = 0.9                        # worth of a goal one second later


def _len(v):
    return np.sqrt((v * v).sum(-1))


def action_features(me, target, speed, opp, mates):
    """(n, k, 8): distance, lane margin, free space at the target, pressure on
    the ball, distance from the target to the nearest team-mate, view of goal, and distance to goal before and after."""
    way = target - me[:, None]
    far = _len(way) + 1e-6
    unit = way / far[..., None]
    rel = opp[:, None] - me[:, None, None]
    along = np.clip((rel * unit[:, :, None]).sum(-1), 0, far[..., None])
    off = _len(rel - along[..., None] * unit[:, :, None])
    # how far each opponent is from reaching the ball's path in time
    lane = (off - 0.5 * 6.5 * along / speed[..., None]).min(-1)
    free = _len(target[:, :, None] - opp[:, None]).min(-1)
    press = np.broadcast_to(_len(opp - me[:, None]).min(-1)[:, None], far.shape)
    mate = _len(target[:, :, None] - mates[:, None]).min(-1)
    view = np.broadcast_to(goal_view(me)[:, None], far.shape)
    goal = np.array([30.0, 0.0])
    before = np.broadcast_to(_len(goal - me)[:, None], far.shape)
    return np.stack([far, lane, free, press, mate, view, before, _len(goal - target)], -1)


def goal_view(p):
    """Angle between the posts, in radians."""
    dx = np.maximum(30.0 - p[..., 0], 0.1)
    return np.arctan2(3.5 - p[..., 1], dx) + np.arctan2(3.5 + p[..., 1], dx)


def place_features(p, opp):
    """p (..., 2) with opp (n, 5, 2) where n is the first axis of p, or None."""
    far = np.sqrt((30 - p[..., 0]) ** 2 + p[..., 1] ** 2)
    if opp is None:                 # typical values when opponents are not known
        free, goal_side = np.full(far.shape, 3.0), np.full(far.shape, 3.0)
    else:
        o = opp if p.ndim == 2 else opp[:, None]
        free = np.minimum(_len(p[..., None, :] - o).min(-1), 8)
        goal_side = (o[..., 0] > p[..., None, 0]).sum(-1).astype(float)
    return np.stack([far, goal_view(p), free, goal_side], -1)


def expand(x):
    """Add a constant, squares and products, so curved shapes can be learned."""
    k = x.shape[-1]
    pairs = [x[..., i] * x[..., j] for i in range(k) for j in range(i, k)]
    return np.concatenate([np.ones(x.shape[:-1] + (1,)), x, np.stack(pairs, -1)], -1)


class Logistic:
    def fit(self, x, y, ridge=1.0, rounds=25):
        """Newton's method with a small penalty on large weights."""
        self.mid, self.size = x.mean(0), x.std(0) + 1e-9
        a, y = expand((x - self.mid) / self.size), y.astype(float)
        w, keep = np.zeros(a.shape[1]), np.full(a.shape[1], ridge)
        keep[0] = 1e-6
        for _ in range(rounds):
            p = 1 / (1 + np.exp(-np.einsum("ij,j->i", a, w).clip(-30, 30)))
            grad = np.einsum("ij,i->j", a, p - y) + keep * w
            hess = np.einsum("ij,i,ik->jk", a, p * (1 - p) + 1e-6, a, optimize=True) + np.diag(keep)
            change = np.linalg.solve(hess, grad)
            w -= change
            if np.abs(change).max() < 1e-6:
                break
        self.w = w
        return self

    def __call__(self, x):
        z = np.clip((x - self.mid) / self.size, -4, 4)
        return 1 / (1 + np.exp(-np.einsum("...j,j->...", expand(z), self.w).clip(-30, 30)))


class Linear:
    def fit(self, x, y, ridge=1.0):
        self.mid, self.size = x.mean(0), x.std(0) + 1e-9
        a = expand((x - self.mid) / self.size)
        self.w = np.linalg.solve(np.einsum("ij,ik->jk", a, a) + ridge * np.eye(a.shape[1]), np.einsum("ij,i->j", a, y))
        return self

    def __call__(self, x):
        z = np.clip((x - self.mid) / self.size, -4, 4)
        return np.einsum("...j,j->...", expand(z), self.w).clip(-1, 1)


class Models:
    def __init__(self, actions, places):
        kind, feat, worked, after, known = actions
        self.action = [Logistic().fit(feat[kind == k], worked[kind == k]) for k in range(3)]
        lost = ~worked & known
        self.after = [Linear().fit(feat[lost & (kind == k)], after[lost & (kind == k)]) for k in range(3)]
        self.spot = Linear().fit(*places)

    def save(self, path):
        parts = {"spot": self.spot}
        parts.update({f"action{k}": x for k, x in enumerate(self.action)})
        parts.update({f"after{k}": x for k, x in enumerate(self.after)})
        np.savez(path, **{f"{n}_{f}": getattr(x, f) for n, x in parts.items() for f in ("mid", "size", "w")})

    @classmethod
    def load(cls, path):
        with np.load(path) as d:
            def part(kind, name):
                x = kind()
                x.mid, x.size, x.w = (d[f"{name}_{f}"] for f in ("mid", "size", "w"))
                return x
            m = object.__new__(cls)
            m.spot = part(Linear, "spot")
            m.action = [part(Logistic, f"action{k}") for k in range(3)]
            m.after = [part(Linear, f"after{k}") for k in range(3)]
        return m

    def works(self, feat, kinds):
        out = np.empty(feat.shape[:-1])
        for k in range(3):
            out[:, kinds == k] = self.action[k](feat[:, kinds == k])
        return out

    def failed(self, feat, kinds):
        out = np.empty(feat.shape[:-1])
        for k in range(3):
            out[:, kinds == k] = self.after[k](feat[:, kinds == k])
        return out

    def place(self, p, opp):
        return self.spot(place_features(p, opp))


def dataset(m):
    """Turn a recorded batch of matches into training data."""
    kind, feat, worked, match, time, team = (np.concatenate(v) for v in zip(*m.actions))
    when = np.full((m.n, m.time + 1), 10 ** 6)          # time and team of the next goal
    who = np.zeros((m.n, m.time + 1), int)
    for g, t, side in m.goals:
        when[g, t], who[g, t] = t, side
    for t in range(m.time - 1, -1, -1):
        later = when[:, t] > 10 ** 5
        when[later, t], who[later, t] = when[later, t + 1], who[later, t + 1]

    def result(match, time, team):
        wait = when[match, time] - time
        worth = SOONER ** (np.minimum(wait, HORIZON) / 10) * np.where(who[match, time] == team, 1, -1)
        return np.where(wait <= HORIZON, worth, 0.0), time + HORIZON < m.time   # and: was it fully seen?

    after, known = result(match, time, team)
    m2, t2, side2, place = (np.concatenate(v) for v in zip(*m.moments))
    y, whole = result(m2, t2, side2)
    return (kind, feat, worked, after, known), (place[whole], y[whole])


def join(sets):
    a, p = zip(*sets)
    return tuple(map(np.concatenate, zip(*a))), tuple(map(np.concatenate, zip(*p)))


def train(matches=300, rounds=3, seed=0, seconds=180, report=None):
    """Learn from hand-written players first, then from the players' own matches."""
    from .brains import Learned, Rules
    from .sim import Matches
    stages, seen = [], []
    for r in range(rounds + 1):
        sets = []
        for side in (0, 1):
            brain = Learned(stages[-1], 0.15) if r else Rules(0.3)
            other = brain if side else Rules(0.3)
            m = Matches([brain, other], matches // 2, seed * 1000 + 10 * r + side, record=True)
            m.play(seconds)
            sets.append(dataset(m))
        seen = (seen if r > 1 else []) + sets       # the hand-written round only starts things off
        stages.append(Models(*join(sets if r == 0 else seen)))
        if report:
            report(r, stages[-1])
    return stages
