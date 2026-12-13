"""The eye: a movable, zoomable aperture over a frozen model's concept space, driven by the original loop.

The archived ecg.json loop (origin/, unchanged): the Homeostatic Coupler's output u sets the
checkerboard's square size q = int(5 + 50u); four splitter taps read the picture; their sum r returns
to the coupler through a four-tick pipeline. It beats every 59 ticks.

Here only the picture changes. The square size becomes the eye's APERTURE:

    q >= 64          blind: the eye sees everything at once, the taps read nothing (as the original
                     sensor went blind above q = 64)
    5 <= q < 64      the eye takes in n(q) things, growing geometrically from one item to its
                     whole memory: small squares = one individual, large squares = a neighbourhood.
                     The Gaussian width that holds n things adapts to how crowded the spot is
    q < 5            finest: only the item under the centre

What the eye sees is a VIEW: soft weights over the items in its memory (plus the cue it is
looking at), w_i ~ exp(-|y_i - c|^2 / 2 sigma^2) around its centre c. The view can be written back
into Qwen as a blend of the items' hidden states (run.py). Four taps read the view, each 0..1:

    focus      the largest single weight              (1 = one item fills the view)
    coherence  1 - weighted spread / typical distance  (1 = everything in view agrees)
    anchor     the view's mean projected on the cue    (1 = the view still is the cue, ~0 = a blur)
    cue share  the cue's own weight in the view

Their sum r (0..4) is what the coupler hears, exactly where the four pixels used to go. Between
ticks the centre moves: a step toward the view's mean (mean shift: the eye slides to where its
view is densest) and a spring back toward the cue (it does not forget what it is looking at).

Every vector here is a unit vector after removing the memory's mean. Nothing in this file sees a
family label.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "origin" / "experiments"))
import ecg_causal_reduction as ecg  # noqa: E402

BLIND_Q, FINE_Q = 64, 5
ETA, KAPPA = 0.3, 0.1          # pull toward the view's mean, spring back toward the cue
TICKS = 240                    # about four beats of the original loop


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Space:
    """Reading vectors for every word, centred on the eye's memory and normalised."""

    def __init__(self, X, memory):
        self.mu = X[memory].mean(0)
        self.Y = unit(X - self.mu)
        M = self.Y[memory]
        D = np.sqrt(np.maximum(2 - 2 * M @ M.T, 0))
        np.fill_diagonal(D, np.inf)
        self.s_nn = float(np.median(D.min(1)))                       # typical nearest neighbour
        self.s_all = float(np.median(D[np.isfinite(D)]))             # typical pair
        self.memory = np.asarray(memory)

    def breadth(self, q):
        """How many things the eye takes in at square size q: one at the finest, the whole memory
        of N at the coarsest, N ** x ** 2 in between with x = (q - 5) / 58, so the middle of the
        board (q = 34) holds N ** 0.25 and q = 46 about sqrt(N). Chosen on synthetic clusters
        before any Qwen run. None = blind."""
        if q is None or q >= BLIND_Q:
            return None
        if q < FINE_Q:
            return 1.0
        return float(len(self.memory)) ** (((q - FINE_Q) / (BLIND_Q - 1 - FINE_Q)) ** 2)

    def field(self, cue):
        """The items the eye can see while looking at a cue: its memory plus the cue (last)."""
        idx = np.append(self.memory[self.memory != cue], cue)
        return idx, self.Y[idx]


def view(P, c, sigma):
    """Soft weights over the points P around centre c. Blind: everything equally."""
    if sigma is None:
        return np.full(len(P), 1.0 / len(P))
    d2 = ((P - c) ** 2).sum(1)
    z = -(d2 - d2.min()) / (2 * sigma * sigma)
    w = np.exp(z)
    return w / w.sum()


def aperture(P, c, n):
    """The Gaussian width at which the view around c holds n things (effective count 1/sum w^2).
    Its width adapts to how crowded the neighbourhood is. Returns (weights, sigma)."""
    if n is None:
        return view(P, c, None), None
    lo, hi = -9.0, 2.0                                    # log sigma
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        w = view(P, c, np.exp(mid))
        if 1.0 / (w @ w) < n:
            lo = mid
        else:
            hi = mid
    sig = float(np.exp(hi))
    return view(P, c, sig), sig


def taps(P, w, cue, s_all, blind):
    """Four 0..1 readings of a view; the cue is the last point of P."""
    if blind:
        return np.zeros(4)
    m = w @ P
    spread = np.sqrt(max(float(w @ ((P - m) ** 2).sum(1)), 0.0))
    anchor = float(m @ P[cue])
    return np.array([w.max(), np.clip(1 - spread / s_all, 0, 1), np.clip(anchor, 0, 1), w[cue]])


class _Picture:
    """What the coupler's table lookup sees: the view at the sensed square size, right now."""

    def __init__(self, eye):
        self.eye = eye

    def __getitem__(self, q):
        return self.eye.look(q)


class Eye:
    """One flight around a cue. drive='coupler' runs the archived loop; otherwise q comes from a
    given schedule (controls). free=True: no spring to the cue, and every beat jumps the eye to a
    new item (a saccade), which becomes the new cue."""

    def __init__(self, space, cue, drive="coupler", schedule=None, eta=ETA, kappa=KAPPA,
                 free=False, rng=None):
        self.S, self.eta, self.kappa, self.free = space, eta, kappa, free
        self.rng = rng or np.random.default_rng(0)
        self.set_cue(cue)
        self.c = self.P[-1].copy()
        self.drive, self.schedule = drive, schedule
        if drive == "coupler":
            self.sim = ecg.Reduced(_Picture(self))
        self.log = []
        self._last = None

    def set_cue(self, cue):
        self.cue = cue
        self.idx, self.P = self.S.field(cue)

    def look(self, q):
        w, sig = aperture(self.P, self.c, self.S.breadth(q))
        t = taps(self.P, w, len(self.P) - 1, self.S.s_all, sig is None)
        self._last = (q, sig, w, t)
        return float(t.sum())

    def step(self, k):
        self._last = None
        if self.drive == "coupler":
            _, u, regime = self.sim.step()
            if self._last is None:                      # pipeline still filling: nothing sensed
                self.look(None)
        else:
            u, regime = np.nan, 0.0
            self.look(int(self.schedule[k]))
        q, sig, w, t = self._last
        beat = bool(self.log) and regime > 0 and self.log[-1]["regime"] <= 0
        rec = dict(tick=k, q=q if q is not None else BLIND_Q, sigma=sig, cue=int(self.cue),
                   idx=self.idx.copy(), w=w, taps=t, r=float(t.sum()), u=float(u),
                   regime=float(regime), beat=beat, c=self.c.copy())
        self.log.append(rec)
        m = w @ self.P
        if self.free and beat:
            seen = {int(x["cue"]) for x in self.log[-120:]}
            options = [int(i) for i in self.S.memory if int(i) not in seen] or list(self.S.memory)
            self.set_cue(int(self.rng.choice(options)))
            self.c = self.P[-1].copy()
            return rec
        self.c = self.c + self.eta * (m - self.c) + (0 if self.free else self.kappa) * (self.P[-1] - self.c)
        return rec

    def fly(self, ticks=TICKS):
        for k in range(ticks):
            self.step(k)
        return self.log


def flight_q(log):
    return np.array([x["q"] for x in log])


def beats(log):
    return int(sum(x["beat"] for x in log))


# ------------------------------------------------------------------ baselines (static views)
def static_views(space, cue, family_of=None, k=4):
    """Views that do not move or pulse. Weights over space.field(cue); the cue is last.
    family_of (labels) is used only by the oracle."""
    idx, P = space.field(cue)
    n = len(P)
    d = np.sqrt(np.maximum(2 - 2 * P[:-1] @ P[-1], 0))
    out = {}
    w = np.zeros(n); w[-1] = 1; out["cue alone"] = w
    w = np.zeros(n); w[int(np.argmin(d))] = 1; out["nearest neighbour"] = w
    w = np.zeros(n); near = np.argsort(d)[:k]; w[near] = 1; w[-1] = 1; out[f"{k} nearest + cue"] = w / w.sum()
    w = np.zeros(n); w[:-1] = 1; out["all memory"] = w / w.sum()
    if family_of is not None:
        same = np.array([family_of[i] == family_of[cue] for i in idx[:-1]])
        w = np.zeros(n)
        if same.any():
            w[:-1][same] = 1
            out["oracle family"] = w / w.sum()
    return out


def purity(idx, w, family_of, cue):
    """Share of a view's weight on the cue's family, the cue itself excluded (scoring only)."""
    same = np.array([family_of[i] == family_of[cue] for i in idx[:-1]])
    rest = w[:-1].sum()
    return float(w[:-1][same].sum() / rest) if rest > 1e-12 else float("nan")


def controls(log, rng):
    """Schedules for the control flights: the eye's own q sequence shuffled, and its mean held fixed."""
    q = flight_q(log)
    sens = q[[x["sigma"] is not None for x in log]]
    fixed = int(round(np.median(sens))) if len(sens) else 40
    return {"shuffled q": rng.permutation(q), "fixed q": np.full(len(q), fixed)}
