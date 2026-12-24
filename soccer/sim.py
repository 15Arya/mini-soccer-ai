"""A small 5-a-side soccer simulator that plays many matches at once.

Everything is an array whose first axis is the match. Players 0-4 are team 0
(attacking right) and 5-9 are team 1 (attacking left). Players 0 and 5 are
goalkeepers. Lengths are metres and one step is 0.1 seconds.

Both teams move in the same way without the ball (see `positions`). Only the
decision of the player with the ball differs, so a match compares "brains".
"""
import numpy as np

LENGTH, WIDTH, GOAL = 60.0, 40.0, 7.0
DT, RUN, CARRY = 0.1, 6.5, 5.6          # seconds per step, running speed, speed with the ball
ROLL = 0.95                             # the ball keeps this share of its speed each step
TOUCH, KEEPER_REACH = 0.9, 1.4
SPOTS = np.array([(-14.0, 0.0), (3.0, 13.0), (3.0, -13.0), (13.0, 0.0)])    # support around the ball
START = np.array([(-28, 0), (-14, 0), (-7, 10), (-7, -10), (-2, 0)], float)
SIDE = np.repeat([0, 1], 5)
SIGN = np.array([1.0, -1.0])


def length(v):
    return np.sqrt((v * v).sum(-1))


def clip_pitch(p, edge=0.5):
    return np.clip(p, (-LENGTH / 2 + edge, -WIDTH / 2 + edge), (LENGTH / 2 - edge, WIDTH / 2 - edge))


class Matches:
    def __init__(self, brains, matches=100, seed=0, record=False):
        self.brains, self.n = brains, matches
        self.rng = np.random.default_rng(seed)
        self.all = np.arange(matches)
        self.pos = np.zeros((matches, 10, 2))
        self.ball, self.roll = np.zeros((matches, 2)), np.zeros((matches, 2))
        self.owner = np.full(matches, -1)
        self.held = np.zeros(matches, int)          # steps since the ball was won
        self.kicker = np.full(matches, -1)          # may not touch the ball again at once
        self.lock = np.zeros(matches, int)
        self.stun = np.zeros((matches, 10), int)
        self.carry_to = np.zeros((matches, 2))
        self.score = np.zeros((matches, 2), int)
        self.time = 0
        self.safe = np.zeros(matches, int)          # steps during which the ball may not be tackled
        self.record, self.goals, self.film = record, [], []
        # one unfinished action per match, waiting for its result
        self.wait_kind = np.full(matches, -1)
        self.wait_feat = np.zeros((matches, 8))
        self.wait_team, self.wait_time = np.zeros(matches, int), np.zeros(matches, int)
        self.actions, self.moments = [], []
        self.count = np.zeros((2, 3, 2), int)       # team, kind (shot/pass/dribble), (tried, worked)
        self.kick_off(np.ones(matches, bool), self.rng.integers(2, size=matches))

    def kick_off(self, who, team):
        k = np.flatnonzero(who)
        t = np.broadcast_to(team, self.n)[k]
        self.pos[k, :5], self.pos[k, 5:] = START, -START
        self.ball[k] = self.roll[k] = 0
        first = t * 5 + 4
        self.pos[k, first] = 0
        self.pos[k, 4 + 5 * (1 - t)] += (np.where(t == 0, 4, -4)[:, None] * np.array([1, 0]))
        self.stun[k] = 0
        self.take(k, first)

    def take(self, k, player, safe=0):
        self.owner[k], self.held[k], self.lock[k] = player, 0, 0
        self.ball[k] = self.carry_to[k] = self.pos[k, player]
        self.roll[k] = 0
        self.safe[k] = np.where(np.asarray(player) % 5 == 0, 20, safe)      # keepers are protected

    # ---- results of actions, for learning and statistics ----
    def finish(self, k, worked):
        k = np.asarray(k)
        worked = np.broadcast_to(worked, k.shape)
        on = self.wait_kind[k] >= 0
        k, worked = k[on], worked[on]
        np.add.at(self.count, (self.wait_team[k], self.wait_kind[k], 0), 1)
        np.add.at(self.count, (self.wait_team[k], self.wait_kind[k], 1), worked)
        if self.record and len(k):
            self.actions.append((self.wait_kind[k].copy(), self.wait_feat[k].copy(), worked.copy(), k.copy(),
                                 self.wait_time[k].copy(), self.wait_team[k].copy()))
        self.wait_kind[k] = -1

    # ---- movement without the ball ----
    def positions(self):
        """Where every player wants to be."""
        pos, ball, n = self.pos, self.ball, self.n
        goal = np.zeros((n, 10, 2))
        # quickest player of each team to a loose ball, and where they meet it
        ahead = np.array([0, 3, 6, 10, 15, 21, 28])
        path = ball[:, None] + self.roll[:, None] * DT * ((1 - ROLL ** ahead) / (1 - ROLL))[None, :, None]
        late = np.maximum(length(pos[:, :, None] - path[:, None]) / RUN / DT, ahead)
        late = np.where(self.stun[:, :, None] > ahead, 99, late)
        meet, when = late.argmin(-1), late.min(-1)
        for t in (0, 1):
            s, me, them = SIGN[t], slice(5 * t, 5 * t + 5), slice(5 - 5 * t, 10 - 5 * t)
            mine, opp, b = pos[:, me] * s, pos[:, them] * s, ball * s
            attacking = (self.owner >= 0) & (self.owner // 5 == t)
            loose = self.owner < 0
            # with the ball: spread out around it and step away from markers
            spots = b[:, None] + SPOTS
            spots[..., 0] = np.clip(spots[..., 0], -LENGTH / 2 + 6, LENGTH / 2 - 7)
            spots[..., 1] = np.clip(spots[..., 1] - 0.6 * b[:, None, 1], -WIDTH / 2 + 3, WIDTH / 2 - 3)
            away = spots[:, :, None] - opp[:, None, 1:]
            d = length(away)
            near = d.argmin(-1)[..., None, None]
            push = np.take_along_axis(away, near, 2)[:, :, 0] / (d.min(-1)[..., None] + 0.5)
            attack = spots + push * np.clip(4 - d.min(-1), 0, 4)[..., None]
            # without it: stand goal-side of a direct opponent, and one player presses
            own_goal = np.array([-LENGTH / 2, 0.0])
            to_goal = own_goal - opp[:, 1:]
            guard = opp[:, 1:] + to_goal / (length(to_goal)[..., None] + 1e-9) * np.where(self.safe > 0, 7.0, 2.0)[:, None, None]     # stand off at restarts
            want = np.where(attacking[:, None, None], attack, guard)
            press = when[:, me][:, 1:].argmin(1) + 1
            spot = np.where(loose[:, None], path[self.all, meet[self.all, press + 5 * t]] * s, b)
            chase = ~attacking & (self.safe == 0)
            want[self.all[chase], press[chase] - 1] = spot[chase]
            # a second defender covers the way to goal
            order = np.argsort(length(mine[:, 1:] - (b + own_goal)[:, None] / 2), 1)
            cover = np.where(order[:, 0] == press - 1, order[:, 1], order[:, 0])
            line = own_goal - b
            block = b + line / (length(line)[:, None] + 1e-9) * np.minimum(6, length(line) / 2)[:, None]
            held = chase & ~loose
            want[self.all[held], cover[held]] = block[held]
            # the goalkeeper narrows the angle, and comes out for a loose ball nearby
            out = b - own_goal
            keeper = own_goal + out / (length(out)[:, None] + 1e-9) * np.minimum(2.5, length(out) / 3)[:, None]
            come = loose & (when[:, 5 * t] <= when.min(1)) & (path[self.all, meet[:, 5 * t], 0] * s < -LENGTH / 2 + 10)
            # ... and moves to where a shot will cross the line
            v = self.roll * s
            cross = b[:, 1] + v[:, 1] / np.minimum(v[:, 0], -1e-6) * (own_goal[0] - b[:, 0])
            shot = loose & (v[:, 0] < -4) & (np.abs(cross) < GOAL / 2 + 1)
            keeper[shot] = np.stack([np.full(self.n, own_goal[0] + 0.8), cross], 1)[shot]
            keeper[come] = (path[self.all, meet[:, 5 * t]] * s)[come]
            goal[:, me] = np.concatenate([keeper[:, None], want], 1) * s
        return clip_pitch(goal)

    # ---- one step ----
    def step(self, think=True):
        rng, all_ = self.rng, self.all
        if think:
            self.decide()
        want = self.positions()
        has = self.owner >= 0
        want[all_[has], self.owner[has]] = self.carry_to[has]
        speed = np.full((self.n, 10), RUN)
        speed[all_[has], self.owner[has]] = CARRY
        speed[self.stun > 0] = 0
        gap = want - self.pos
        far = length(gap)
        self.pos = clip_pitch(self.pos + gap * np.minimum(1, speed * DT / (far + 1e-9))[..., None], 0)

        # a loose ball rolls; the first player it passes close to may control it
        old = self.ball.copy()
        self.ball = np.where(has[:, None], self.ball, self.ball + self.roll * DT)
        pace = length(self.roll)
        self.roll *= ROLL
        seg = self.ball - old
        u = np.clip(((self.pos - old[:, None]) * seg[:, None]).sum(-1) / ((seg * seg).sum(-1)[:, None] + 1e-9), 0, 1)
        dist = length(self.pos - (old[:, None] + u[..., None] * seg[:, None]))
        reach = np.where(np.arange(10) % 5 == 0, KEEPER_REACH, TOUCH)
        skill = np.where(np.arange(10) % 5 == 0, 1.25, 1.1)
        chance = np.clip(skill - pace[:, None] / 32, 0.1, 1)
        can = (dist < reach) & ~has[:, None] & (self.stun == 0) & (rng.random(dist.shape) < chance)
        can[all_[self.lock > 0], self.kicker[self.lock > 0]] = False
        first = np.where(can, u + dist * 1e-3, 9).argmin(1)
        got = can.any(1)

        # goals and balls that leave the pitch (unless someone touched them first)
        y_at = old[:, 1] + seg[:, 1] * np.clip((LENGTH / 2 - np.abs(old[:, 0])) / (np.abs(seg[:, 0]) + 1e-9), 0, 1)
        over = (np.abs(self.ball[:, 0]) > LENGTH / 2) & ~got & ~has
        goal = over & (np.abs(y_at) < GOAL / 2)
        out = (over & ~goal) | ((np.abs(self.ball[:, 1]) > WIDTH / 2) & ~got & ~has)

        k = np.flatnonzero(got)
        if len(k):
            same = first[k] // 5 == self.kicker[k] // 5
            self.finish(k, same & (self.wait_kind[k] == 1))
            self.take(k, first[k])
        k = np.flatnonzero(goal)
        if len(k):
            team = (self.ball[k, 0] < 0).astype(int)
            np.add.at(self.score, (k, team), 1)
            self.finish(k, (self.wait_team[k] == team) & (self.wait_kind[k] == 0))
            self.goals += [(int(m), self.time, int(t)) for m, t in zip(k, team)]
            loser = np.zeros(self.n, int)
            loser[k] = 1 - team
            self.kick_off(goal, loser)
        k = np.flatnonzero(out)
        if len(k):                                          # nearest opponent restarts play
            self.finish(k, False)
            team = 1 - self.kicker[k] // 5
            self.ball[k] = clip_pitch(self.ball[k], 1.0)
            d = length(self.pos[k] - self.ball[k][:, None]) + 99 * (SIDE[None] != team[:, None])
            d[:, [0, 5]] += np.where(np.abs(self.ball[k, 0]) > LENGTH / 2 - 2, -98 * (d[:, [0, 5]] < 99).T, 0).T
            p = d.argmin(1)
            self.pos[k, p] = self.ball[k]
            self.take(k, p, safe=10)

        # tackles
        has = self.owner >= 0
        k = all_[has]
        o = self.owner[k]
        d = length(self.pos[k] - self.pos[k, o][:, None])
        rival = (SIDE[None] != (o // 5)[:, None]) & (self.stun[k] == 0) & (d < 1.2)
        win = rival & (rng.random(d.shape) < 0.07) & ((self.held[k] > 2) & (self.safe[k] == 0))[:, None]
        lost = win.any(1)
        if lost.any():
            m, thief = k[lost], win[lost].argmax(1)
            self.finish(m, False)
            self.stun[m, self.owner[m]] = 8
            self.take(m, thief)
        has = self.owner >= 0
        self.ball[has] = self.pos[all_[has], self.owner[has]]
        done = (self.wait_kind == 2) & (self.time - self.wait_time >= 8)
        self.finish(np.flatnonzero(done), True)
        self.stun = np.maximum(0, self.stun - 1)
        self.lock = np.maximum(0, self.lock - 1)
        self.safe = np.maximum(0, self.safe - 1)
        self.held += 1
        self.time += 1

    def decide(self):
        ready = (self.owner >= 0) & (self.held % 3 == 2) & (self.safe <= 3)
        for t in (0, 1):
            k = np.flatnonzero(ready & (self.owner // 5 == t))
            if not len(k):
                continue
            s, o = SIGN[t], self.owner[k] - 5 * t
            team, opp = self.pos[k, 5 * t:5 * t + 5] * s, self.pos[k, 5 - 5 * t:10 - 5 * t] * s
            brain = self.brains[t]
            if hasattr(brain, "choose_in"):
                kind, target, speed, feat = brain.choose_in(self, k, t, team, opp, o, self.rng)
            else:
                kind, target, speed, feat = brain.choose(team, opp, o, self.rng)
            if self.record and self.time % 9 == 2:
                from .learn import place_features
                self.moments.append((k, np.full(len(k), self.time), np.full(len(k), t),
                                     place_features(team[np.arange(len(k)), o], opp)))
            self.act(k, t, kind, target, speed, feat)

    def act(self, k, t, kind, target, speed, feat):
        """Carry out the chosen actions of team t in matches k."""
        s, kick = SIGN[t], kind < 2
        busy = self.wait_kind[k] == 2
        self.finish(k[kick & busy], True)
        new = kick | ~busy
        m = k[new]
        self.wait_kind[m], self.wait_feat[m] = kind[new], feat[new]
        self.wait_team[m], self.wait_time[m] = t, self.time
        self.carry_to[k[~kick]] = target[~kick] * s
        m = k[kick]
        if len(m):
            way = target[kick] * s - self.ball[m]
            wobble = np.where(kind[kick] == 0, 0.09, 0.055)         # hard shots are less accurate
            turn = np.arctan2(way[:, 1], way[:, 0]) + self.rng.normal(0, 1, len(m)) * wobble
            pace = speed[kick] * self.rng.normal(1, 0.05, len(m))
            self.roll[m] = np.stack([np.cos(turn), np.sin(turn)], 1) * pace[:, None]
            self.kicker[m], self.lock[m] = self.owner[m], 4
            self.owner[m] = -1

    # ---- looking ahead ----
    def copy(self, rows, brains, rng):
        """New matches that continue from the given ones."""
        c = object.__new__(Matches)
        for name, x in self.__dict__.items():
            same = isinstance(x, np.ndarray) and name not in ("count", "all")
            c.__dict__[name] = x[rows].copy() if same else x
        c.n, c.all, c.brains, c.rng = len(rows), np.arange(len(rows)), brains, rng
        c.record, c.goals, c.count = False, [], np.zeros_like(self.count)
        return c

    def look_ahead(self, steps, side, models):
        """Play on, then say how good things are for `side` (see learn.py for the scale)."""
        from .learn import SOONER
        start, result, open_ = self.time, np.zeros(self.n), np.ones(self.n, bool)
        for i in range(steps):
            self.step(think=i > 0)
            for g, t, team in self.goals:
                if open_[g]:
                    result[g] = SOONER ** ((t - start) / 10) * (1 if team == side else -1)
                    open_[g] = False
            self.goals = []
        for t in (0, 1):
            k = np.flatnonzero(open_ & (self.owner >= 0) & (self.owner // 5 == t))
            if len(k):
                s = SIGN[t]
                v = models.place(self.pos[k, self.owner[k]] * s, self.pos[k, 5 - 5 * t:10 - 5 * t] * s)
                result[k] = v * SOONER ** (steps / 10) * (1 if t == side else -1)
        return result

    def play(self, seconds=180, film=False):
        for _ in range(int(seconds / DT)):
            self.step()
            if film and self.time % 2 == 0:
                self.film.append([[round(float(v), 1) for v in self.pos[0].ravel()],
                                  [round(float(v), 1) for v in self.ball[0]],
                                  int(self.owner[0]), self.score[0].tolist()])
        return self.score
