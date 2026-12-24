"""Decisions for the player with the ball.

Every brain looks at the same 19 choices:
  0-2    shoot at the left, middle or right of the goal
  3-10   pass to each of the 4 team-mates, to their feet or ahead of them
  11-18  dribble 4 metres in one of 8 directions
"""
import numpy as np

from .learn import SOONER, action_features
from .sim import GOAL, LENGTH, clip_pitch, length

KIND = np.array([0] * 3 + [1] * 8 + [2] * 8)            # 0 shot, 1 pass, 2 dribble
AIM = np.array([(LENGTH / 2, y) for y in (-GOAL / 2 + 0.9, 0, GOAL / 2 - 0.9)])
TURN = np.stack([np.cos(np.arange(8) * np.pi / 4), np.sin(np.arange(8) * np.pi / 4)], 1)


def choices(team, me, mates):
    """Targets and kick speeds: (n, 19, 2) and (n, 19)."""
    n = len(me)
    aim = np.broadcast_to(AIM, (n, 3, 2))
    ahead = mates + np.array([4.0, 0.0])
    run = me[:, None] + 4 * TURN
    target = np.concatenate([aim, mates, clip_pitch(ahead, 1.5), clip_pitch(run, 0.7)], 1)
    far = length(target - me[:, None])
    speed = np.clip(6.5 + 0.55 * far, 8, 22)
    speed[:, :3], speed[:, 11:] = 25.0, 5.6
    return target, speed


def look(team, owner):
    """The player with the ball and the other four, for each match."""
    n = len(team)
    me = team[np.arange(n), owner]
    others = np.argsort(np.arange(5)[None] == owner[:, None], 1, kind="stable")[:, :4]
    return me, np.take_along_axis(team, others[..., None], 1)


class Brain:
    def options(self, team, opp, owner):
        me, mates = look(team, owner)
        target, speed = choices(team, me, mates)
        return me, mates, target, speed, action_features(me, target, speed, opp, mates)

    def choose(self, team, opp, owner, rng):
        me, mates, target, speed, feat = self.options(team, opp, owner)
        v = self.score(me, mates, opp, target, speed, feat, owner, rng)
        v = np.where((owner == 0)[:, None] & (KIND != 1), -np.inf, v)       # goalkeepers only pass
        pick = v.argmax(1)
        r = np.arange(len(pick))
        return KIND[pick], target[r, pick], speed[r, pick], feat[r, pick]


class Rules(Brain):
    """Hand-written: shoot when close, pass when pressed, otherwise run at goal."""
    def __init__(self, random_share=0.0, shoot=28, press=1.5, forward=0.8, lane=3.0):
        self.random_share, self.shoot, self.press = random_share, shoot, press
        self.forward, self.lane = forward, lane

    def score(self, me, mates, opp, target, speed, feat, owner, rng):
        n = len(me)
        to_goal = length(np.array([LENGTH / 2, 0]) - me)
        pressed = length(opp - me[:, None]).min(1) < self.press
        lane, free = feat[..., 1], feat[..., 2]
        v = np.zeros((n, 19))
        v[:, :3] = np.where(to_goal < self.shoot, 100, -100)[:, None] + lane[:, :3]
        gain = target[:, 3:11, 0] - me[:, None, 0]
        v[:, 3:11] = np.where(pressed, 50, -50)[:, None] + (self.forward * np.where(owner == 0, 0.25, 1))[:, None] * gain + self.lane * np.minimum(lane[:, 3:11], 3) + free[:, 3:11]
        closer = to_goal[:, None] - length(np.array([LENGTH / 2, 0]) - target[:, 11:])
        v[:, 11:] = closer + 1.5 * np.minimum(free[:, 11:], 4)
        if self.random_share:                                   # for collecting varied data
            wild = rng.random(n) < self.random_share
            kind = rng.integers(3, size=n)
            noise = rng.random((n, 19)) + (KIND[None] == kind[:, None])
            noise[:, :3] -= 9 * (to_goal > 26)[:, None]
            v = np.where(wild[:, None], noise, v)
        return v


class Learned(Brain):
    """Picks the choice with the best expected result, using models fitted to match data:
    chance it works x value if it does + chance it fails x value if it does not."""
    def __init__(self, models, random_share=0.0):
        self.models, self.random_share = models, random_share

    def score(self, me, mates, opp, target, speed, feat, owner, rng):
        p = self.models.works(feat, KIND)
        value = self.models.place(target, opp) * SOONER ** (feat[..., 0] / speed)
        v = p * np.where(KIND == 0, 1.0, value) + (1 - p) * self.models.failed(feat, KIND)
        if self.random_share:
            wild = rng.random(len(me)) < self.random_share
            silly = (KIND == 0) & (feat[..., 6] > 26)
            v = np.where(wild[:, None], rng.random(v.shape) + 0.5 * (KIND == 0) - 9 * silly, v)
        return v


class Search(Learned):
    """Looks further ahead: copies the match, plays out its best few choices many
    times (both teams then use the learned player) and picks the best average result.

    trust: 0 follows the learned score, 1 follows the play-outs only.
    """
    def __init__(self, models, options=4, tries=12, steps=20, trust=0.5):
        super().__init__(models)
        self.options_kept, self.tries, self.steps, self.trust = options, tries, steps, trust

    def choose_in(self, match, k, side, team, opp, owner, rng):
        me, mates, target, speed, feat = self.options(team, opp, owner)
        v = self.score(me, mates, opp, target, speed, feat, owner, rng)
        v = np.where((owner == 0)[:, None] & (KIND != 1), -np.inf, v)
        n, m, r = len(k), self.options_kept, self.tries
        top = np.argpartition(-v, m, 1)[:, :m]                  # n, m
        row = np.repeat(np.arange(n), m * r)
        pick = np.repeat(top.reshape(-1), r)
        copy = match.copy(k[row], [Learned(self.models)] * 2, rng)
        copy.act(np.arange(len(row)), side, KIND[pick], target[row, pick], speed[row, pick], feat[row, pick])
        result = copy.look_ahead(self.steps, side, self.models).reshape(n, m, r).mean(-1)
        rows = np.arange(n)[:, None]
        mix = (1 - self.trust) * v[rows, top] + self.trust * result
        pick = top[np.arange(n), mix.argmax(1)]
        i = np.arange(n)
        return KIND[pick], target[i, pick], speed[i, pick], feat[i, pick]
