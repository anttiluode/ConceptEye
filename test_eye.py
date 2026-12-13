"""Offline checks: python -m unittest -v   (no download; a tiny random Qwen stands in)."""
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np

import eye as E


def clusters(F=12, K=6, d=64, noise=0.6, seed=0):
    rng = np.random.default_rng(seed)
    X = np.repeat(rng.normal(size=(F, d)), K, 0) + noise * rng.normal(size=(F * K, d))
    return X, np.repeat(np.arange(F), K)


class EyeTest(unittest.TestCase):
    def setUp(self):
        self.X, self.fam = clusters()
        self.mem = [i for i in range(len(self.X)) if i % 6 < 4 and self.fam[i] < 10]
        self.S = E.Space(self.X, self.mem)

    def test_loop_beats_like_the_original(self):
        lg = E.Eye(self.S, 4).fly(240)
        self.assertGreaterEqual(E.beats(lg), 3)                # about every 59 ticks
        q = E.flight_q(lg)
        self.assertTrue((q >= E.BLIND_Q).any() and (q < E.FINE_Q).any())   # the blink: blind, then finest

    def test_finest_is_the_cue_and_wide_is_a_neighbourhood(self):
        lg = E.Eye(self.S, 4).fly(240)
        fine = [x for x in lg if x["sigma"] is not None and x["q"] < E.FINE_Q]
        self.assertGreater(min(x["w"][-1] for x in fine), 0.9)
        hover = [x for x in lg if x["sigma"] is not None and x["q"] >= 40]
        pur = np.mean([E.purity(x["idx"], x["w"], self.fam, 4) for x in hover])
        self.assertGreater(pur, 2 * E.purity(*self._all(4), self.fam, 4))

    def _all(self, c):
        idx, P = self.S.field(c)
        return idx, E.static_views(self.S, c)["all memory"]

    def test_aperture_holds_n(self):
        idx, P = self.S.field(4)
        for n in (1.5, 4, 12):
            w, _ = E.aperture(P, P[-1], n)
            self.assertAlmostEqual(1 / (w @ w), n, delta=0.05 * n)

    def test_no_labels_in_the_eye(self):
        a = E.Eye(self.S, 4).fly(120)
        b = E.Eye(self.S, 4).fly(120)                          # deterministic, and nothing reads fam
        self.assertTrue(all(np.allclose(x["w"], y["w"]) for x, y in zip(a, b)))


class QwenPathTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import qwen
        cls.q = qwen
        cls.lm = qwen.tiny()

    def test_slot_and_track(self):
        ids, pos = self.lm.slot("banana")
        self.assertIsNotNone(pos)
        t = self.lm.track("banana")
        self.assertEqual(t.shape, (len(self.lm.band), 64))

    def test_write_back_changes_the_answer(self):
        T = np.stack([self.lm.track(w) for w in ("banana", "hammer")])
        lp = self.lm.ask(T, self.q.KIND)
        self.assertFalse(np.allclose(lp[0], lp[1]))
        self.assertFalse(np.allclose(lp[0], self.lm.plain(self.q.KIND)))

    def test_blend_keeps_norm(self):
        T = np.random.default_rng(0).normal(size=(3, 4, 16))
        v = self.q.blend(T, np.arange(3), np.array([0.2, 0.3, 0.5]))
        want = (np.array([0.2, 0.3, 0.5])[:, None] * np.linalg.norm(T, axis=-1)).sum(0)
        self.assertTrue(np.allclose(np.linalg.norm(v, axis=-1), want))

    def test_end_to_end(self):
        import harvest
        import run
        with tempfile.TemporaryDirectory() as d:
            path = harvest.harvest(self.lm, Path(d) / "h.npz", log=lambda *a: None)
            H = run.load(path)
            run.run(H, self.lm, Path(d), ticks=60, free_ticks=60, log=lambda *a: None)
            self.assertTrue((Path(d) / "report.md").exists())
            data = json.loads((Path(d) / "flight.json").read_text())
            self.assertEqual(len(data["flights"]), 1 + run.SHOW)
            self.assertTrue(all(t["kind"] for t in data["flights"][1]["ticks"]))


if __name__ == "__main__":
    unittest.main()
