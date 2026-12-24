import tempfile
import unittest
from pathlib import Path

import numpy as np

from soccer.brains import KIND, Learned, Rules, Search
from soccer.learn import Linear, Logistic, Models, dataset, train
from soccer.sim import CARRY, DT, LENGTH, RUN, WIDTH, Matches


class Simulator(unittest.TestCase):
    def test_nothing_breaks_the_rules(self):
        m = Matches([Rules(0.3), Rules(0.3)], 50, 1, record=True)
        for _ in range(600):
            before, score = m.pos.copy(), m.score.sum(1)
            m.step()
            self.assertTrue((np.abs(m.pos[..., 0]) <= LENGTH / 2).all() and (np.abs(m.pos[..., 1]) <= WIDTH / 2).all())
            same = m.score.sum(1) == score
            moved = np.sqrt(((m.pos - before) ** 2).sum(-1))[same]
            self.assertLessEqual(np.sort(moved, 1)[:, :9].max(), RUN * DT + 1e-6)   # one may restart play
            has = m.owner >= 0
            np.testing.assert_allclose(m.ball[has], m.pos[np.flatnonzero(has), m.owner[has]])
        self.assertEqual(m.score.sum(), len(m.goals))
        self.assertLess(CARRY, RUN)

    def test_same_seed_same_match(self):
        a, b = (Matches([Rules(), Rules()], 20, 7).play(30) for _ in range(2))
        np.testing.assert_array_equal(a, b)

    def test_no_side_has_an_advantage(self):
        s = Matches([Rules(), Rules()], 600, 3).play(120)
        d = s[:, 0] - s[:, 1]
        self.assertLess(abs(d.mean()), 4 * d.std() / len(d) ** 0.5)

    def test_copy_leaves_the_original_alone(self):
        m = Matches([Rules(), Rules()], 5, 2)
        m.play(10)
        pos, score, owner, time = m.pos.copy(), m.score.copy(), m.owner.copy(), m.time
        c = m.copy(np.repeat(np.arange(5), 4), [Rules(), Rules()], np.random.default_rng(0))
        c.play(10)
        np.testing.assert_array_equal(m.pos, pos)
        np.testing.assert_array_equal(m.score, score)
        np.testing.assert_array_equal(m.owner, owner)
        self.assertEqual((m.time, c.n), (time, 20))


class Learning(unittest.TestCase):
    def test_recovers_known_answers(self):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(40000, 3))
        p = 1 / (1 + np.exp(-(0.5 + x[:, 0] - x[:, 1] * x[:, 2])))
        self.assertLess(np.abs(Logistic().fit(x, rng.random(len(x)) < p)(x) - p).mean(), 0.02)
        y = 0.1 * x[:, 0] + 0.05 * x[:, 1] ** 2
        self.assertLess(np.abs(Linear().fit(x, y)(x) - y).mean(), 0.01)

    def test_goal_labels(self):
        m = Matches([Rules(0.3), Rules(0.3)], 20, 4, record=True)
        m.play(40)
        after, known = dataset(m)[0][3:]
        match, time, team = (np.concatenate([a[i] for a in m.actions]) for i in (3, 4, 5))
        for i in range(0, len(after), 25):
            later = sorted((t, s) for g, t, s in m.goals if g == match[i] and t >= time[i])
            want = 0.0
            if later and later[0][0] - time[i] <= 100:
                want = 0.9 ** ((later[0][0] - time[i]) / 10) * (1 if later[0][1] == team[i] else -1)
            self.assertAlmostEqual(after[i], want)

    def test_fully_trained_player_wins(self):
        """Uses the model in the project (three rounds of training), on new matches."""
        model = Models.load(Path(__file__).parent.parent / "model.npz")
        for brains, sign in (([Learned(model), Rules()], 1), ([Rules(), Learned(model)], -1)):
            s = Matches(brains, 60, 6).play(120)
            self.assertGreater(((s[:, 0] - s[:, 1]) * sign).mean(), 1)

    def test_training_saving_and_search_run(self):
        model = train(40, 1, seed=5, seconds=120)[-1]
        s = Matches([Learned(model), Rules()], 60, 6).play(120)
        with tempfile.TemporaryDirectory() as d:
            model.save(Path(d) / "m.npz")
            again = Models.load(Path(d) / "m.npz")
        np.testing.assert_array_equal(Matches([Learned(again), Rules()], 60, 6).play(120), s)
        m = Matches([Search(model, tries=3), Learned(model)], 3, 8)
        m.play(15)
        self.assertGreater(m.count[0, :, 0].sum(), 0)
        self.assertEqual(len(KIND), 19)


if __name__ == "__main__":
    unittest.main()
