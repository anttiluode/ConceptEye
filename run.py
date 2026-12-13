"""ConceptEye's first test: can the eye show Qwen the KIND of a thing it has never seen, from an
unlabeled memory, and still give the individual back?

    python run.py                    the full test (GPU for Qwen's answers, a few minutes)
    python run.py --no-qwen          geometry only, CPU, seconds

Protocol
--------
Memory: 4 members of each of 16 families (64 items, no labels). New cues: the 2 other members of
each of those families (32 cues, e.g. banana after apple, peach, pear, cherry). Strangers: 2 members
of each of 4 families the eye has never met (8 cues).

For each cue, the eye flies for 240 ticks with the archived loop. Every second tick its view is
written into Qwen (qwen.py) and Qwen is asked KIND and NAME. Scores, all against the untouched slot:
    kind   Qwen's calibrated choice among the 20 family names is the cue's family
    name   Qwen's calibrated choice among all 120 words is the cue itself
    purity share of the view's weight (cue excluded) on the cue's family: geometry, no Qwen

Views that do not fly, written back the same way:
    cue alone, nearest neighbour, 4 nearest + cue, all memory, oracle family (uses labels)
Flights with the eye's own q sequence shuffled, held at its median, and replayed from another cue.

Families and the seen/new split are drawn with a fixed seed. Labels are used only for scoring and
for the oracle row.
"""

import argparse
import json
from pathlib import Path
import numpy as np

import eye as E
import words as W

HERE = Path(__file__).parent
SEED = 20261213
READ = 8                       # block whose state the eye navigates (inside the write-back band)
STRIDE = 2                     # ask Qwen every second tick of a flight
SHOW = 6                       # flights recorded tick by tick for the viewer


def load(path):
    h = np.load(path, allow_pickle=False)
    return dict(T=h["tracks"].astype(np.float32), words=[str(w) for w in h["words"]],
                family=[str(f) for f in h["family"]], families=[str(f) for f in h["families"]],
                band=[int(b) for b in h["band"]], name_ids=json.loads(str(h["name_ids"])),
                word_ids=json.loads(str(h["word_ids"])))


def split(H, rng):
    fams = list(H["families"])
    unseen = set(rng.choice(fams, W.UNSEEN_FAMILIES, replace=False).tolist())
    memory, new, strangers = [], [], []
    for f in fams:
        idx = [i for i, g in enumerate(H["family"]) if g == f]
        idx = list(rng.permutation(idx))
        if f in unseen:
            strangers += [int(i) for i in idx[:2]]
        else:
            memory += [int(i) for i in idx[:W.SEEN]]
            new += [int(i) for i in idx[W.SEEN:W.KEEP]]
    return sorted(memory), new, strangers, sorted(unseen)


class Speaker:
    """Write views into Qwen; score KIND (family names) and NAME (words), calibrated on the plain slot."""

    def __init__(self, lm, H):
        self.lm, self.H = lm, H
        self.fams = H["families"]
        # Family names from words.py (not the harvest), so a fixed synonym list needs no new harvest.
        self.fam_ids = [sorted({i for a in W.FAMILIES[f][0] for i in lm.word_ids(a)}) for f in self.fams]
        self.word_ids = [H["word_ids"][w] for w in H["words"]]
        from qwen import KIND, NAME
        self.base = {"kind": lm.plain(KIND), "name": lm.plain(NAME)}   # Dec 13 fix: was plain("kind")

    def _lse(self, lp, ids):
        return np.logaddexp.reduce(lp[..., ids], axis=-1) if ids else np.full(lp.shape[:-1], -np.inf)

    def reducer(self, which):
        base = self.base[which]
        groups = self.fam_ids if which == "kind" else self.word_ids
        b = np.array([self._lse(base, g) for g in groups])

        def reduce(lp):
            sc = np.stack([self._lse(lp, g) for g in groups], 1) - b
            top = lp.argmax(1)
            return [(int(s.argmax()), self.lm.decode(t)) for s, t in zip(sc, top)]
        return reduce

    def ask(self, views):
        """views: list of (idx, w). Returns [(kind_choice, kind_top1, name_choice, name_top1)]."""
        from qwen import KIND, NAME, blend
        T = self.H["T"]

        class Lazy:
            def __len__(self):
                return len(views)

            def __getitem__(self, s):
                return np.stack([blend(T, i, w) for i, w in views[s]])
        k = self.lm.ask(Lazy(), KIND, reduce=self.reducer("kind"))
        n = self.lm.ask(Lazy(), NAME, reduce=self.reducer("name"))
        return [(a[0], a[1], b[0], b[1]) for a, b in zip(k, n)]


def run(H, lm=None, out=HERE / "runs", ticks=E.TICKS, log=print, free_ticks=600):
    rng = np.random.default_rng(SEED)
    memory, new, strangers, unseen = split(H, rng)
    fam = H["family"]
    X = H["T"][:, H["band"].index(READ) if READ in H["band"] else -1]
    S = E.Space(X, memory)
    cues = [(c, "new member") for c in new] + [(c, "stranger") for c in strangers]
    log(f"memory {len(memory)} items, {len(new)} new members, {len(strangers)} strangers "
        f"(unseen families: {', '.join(unseen)})")

    # ---------------------------------------------------------------- flights and views
    flights, statics = {}, {}
    for j, (c, _) in enumerate(cues):
        lg = E.Eye(S, c).fly(ticks)
        flights[(c, "eye")] = lg
        ctrl = E.controls(lg, np.random.default_rng(SEED + j))
        for name, sched in ctrl.items():
            flights[(c, name)] = E.Eye(S, c, drive="schedule", schedule=sched).fly(ticks)
        statics[c] = E.static_views(S, c, fam)
    for j, (c, _) in enumerate(cues):                     # replay: the next cue's q sequence
        other = cues[(j + 1) % len(cues)][0]
        flights[(c, "replayed q")] = E.Eye(S, c, drive="schedule",
                                           schedule=E.flight_q(flights[(other, "eye")])).fly(ticks)
    drives = ["eye", "shuffled q", "fixed q", "replayed q"]

    # ---------------------------------------------------------------- Qwen reads the views
    said = {}
    if lm is not None:
        sp = Speaker(lm, H)
        jobs = []
        for c, _ in cues:
            idx = S.field(c)[0]
            for name, w in statics[c].items():
                jobs.append(((c, name, None), (idx, w)))
            for d in drives:
                for x in flights[(c, d)]:
                    if x["tick"] % STRIDE == 0 or (d == "eye" and c in [k for k, _ in cues[:SHOW]]):
                        jobs.append(((c, d, x["tick"]), (x["idx"], x["w"])))
        log(f"asking Qwen about {len(jobs)} views (x2 questions) ...")
        for (key, _), ans in zip(jobs, sp.ask([v for _, v in jobs])):
            said[key] = ans

    def score(c, key):
        a = said.get(key)
        if a is None:
            return None
        return dict(kind=float(H["families"][a[0]] == fam[c]), name=float(a[2] == c),
                    kind_said=a[1].strip(), kind_choice=H["families"][a[0]], name_choice=H["words"][a[2]],
                    name_said=a[3].strip())

    # ---------------------------------------------------------------- tables
    rows = {}
    for c, kind in cues:
        idx = S.field(c)[0]
        for name, w in statics[c].items():
            r = dict(purity=E.purity(idx, w, fam, c), cue_weight=float(w[-1]))
            s = score(c, (c, name, None))
            if s:
                r.update(kind=s["kind"], name=s["name"], both=s["kind"] * s["name"])
            rows.setdefault((kind, name), []).append(r)
        for d in drives:
            lg = flights[(c, d)]
            sensed = [x for x in lg if x["sigma"] is not None]
            r = dict(purity=float(np.nanmean([E.purity(x["idx"], x["w"], fam, c) for x in sensed])),
                     cue_weight=float(np.mean([x["w"][-1] for x in lg])), beats=E.beats(lg),
                     hover_q=float(np.median([x["q"] for x in sensed])) if sensed else float("nan"))
            sc = [(x, score(c, (c, d, x["tick"]))) for x in lg]
            sc = [(x, s) for x, s in sc if s]
            if sc:
                r["kind"] = float(np.mean([s["kind"] for _, s in sc]))
                r["name"] = float(np.mean([s["name"] for _, s in sc]))
                wide = [s["kind"] for x, s in sc if x["sigma"] is not None and x["q"] >= r["hover_q"] - 3]
                fine = [s["name"] for x, s in sc if x["sigma"] is not None and x["q"] < E.FINE_Q + 15]
                r["both"] = float(bool(wide) and bool(fine) and np.mean(wide) >= 0.5 and np.mean(fine) >= 0.5)
            rows.setdefault((kind, d), []).append(r)

    order = ["cue alone", "nearest neighbour", "4 nearest + cue", "all memory", "oracle family"] + drives
    lines = ["# ConceptEye: first test", "",
             f"Memory {len(memory)} unlabeled items from {len(H['families']) - len(unseen)} families; "
             f"{len(new)} new members of those families and {len(strangers)} strangers from "
             f"{len(unseen)} unseen families ({', '.join(unseen)}). Navigation block {READ}, write-back band "
             f"{H['band'][0]}..{H['band'][-1]}. {ticks} ticks per flight; Qwen asked every {STRIDE}nd tick.", "",
             "kind: Qwen names the cue's family (chance 1/20). name: Qwen names the cue itself (chance 1/"
             f"{len(H['words'])}). purity: share of the view on the cue's family. For flights these are "
             "averages over ticks; both = kind on most hover ticks AND name on most fine ticks.", ""]
    summary = {}
    for kind in ("new member", "stranger"):
        lines += [f"## {kind}s", "", "|View|Purity|Cue weight|Kind|Name|Both|Beats|Hover q|",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for m in order:
            rs = rows.get((kind, m))
            if not rs:
                continue
            agg = {}
            for k in ("purity", "cue_weight", "kind", "name", "both", "beats", "hover_q"):
                v = np.array([r[k] for r in rs if k in r], dtype=float)
                if np.isfinite(v).any():
                    agg[k] = float(np.nanmean(v))
            summary[f"{kind}|{m}"] = agg
            f = lambda k, p=2: f"{agg[k]:.{p}f}" if k in agg else "–"  # noqa: E731
            lines.append(f"|{m}|{f('purity')}|{f('cue_weight')}|{f('kind')}|{f('name')}|{f('both')}|"
                         f"{f('beats', 1)}|{f('hover_q', 0)}|")
        lines.append("")

    # ---------------------------------------------------------------- what Qwen said, one flight
    if said:
        c = cues[0][0]
        lines += [f"## One flight: {H['words'][c]} ({fam[c]})", "", "|Tick|q|Things in view|Top of view|Kind said|Name said|",
                  "|---:|---:|---:|---|---|---|"]
        for x in flights[(c, "eye")][::6]:
            s = score(c, (c, "eye", x["tick"]))
            if not s:
                continue
            top = ", ".join(H["words"][x["idx"][i]] for i in np.argsort(-x["w"])[:3])
            n = S.breadth(x["q"] if x["sigma"] is not None else None)
            lines.append(f"|{x['tick']}|{x['q']}|{'all' if n is None else f'{n:.1f}'}|{top}|"
                         f"{s['kind_choice']} ({s['kind_said']})|{s['name_choice']} ({s['name_said']})|")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "report.json").write_text(json.dumps(dict(summary=summary, memory=memory, new=new, strangers=strangers,
                                                     unseen=unseen, read=READ, ticks=ticks), indent=1))
    print("\n".join(lines))

    # ---------------------------------------------------------------- viewer data
    if lm is not None:
        viewer(H, S, cues, flights, said, lm, out, free_ticks, log)
    return summary


def viewer(H, S, cues, flights, said, lm, out, free_ticks, log):
    """runs/flight.json for index.html: a 2-D map and flights with what Qwen said at every tick."""
    pts = S.Y
    pc = np.linalg.svd(pts[S.memory] - pts[S.memory].mean(0), full_matrices=False)[2][:2]
    xy = (pts - pts[S.memory].mean(0)) @ pc.T
    scale = float(np.abs(xy).max())

    def proj(v):
        return ((v - pts[S.memory].mean(0)) @ pc.T / scale).round(4).tolist()

    sp = Speaker(lm, H)
    shown = []
    free = E.Eye(S, int(S.memory[0]), free=True, rng=np.random.default_rng(SEED)).fly(free_ticks)
    log(f"free flight: {E.beats(free)} beats, asking Qwen about {len(free)} views ...")
    free_said = sp.ask([(x["idx"], x["w"]) for x in free])
    for name, lg, ans in [("free flight", free, free_said)] + [
            (H["words"][c], flights[(c, "eye")], [said.get((c, "eye", x["tick"])) for x in flights[(c, "eye")]])
            for c, _ in cues[:SHOW]]:
        ticks = []
        for x, a in zip(lg, ans):
            order = np.argsort(-x["w"])[:5]
            n = S.breadth(x["q"] if x["sigma"] is not None else None)
            ticks.append(dict(q=int(x["q"]), n=None if n is None else round(n, 2), regime=x["regime"],
                              beat=x["beat"], cue=int(x["cue"]), c=proj(x["c"]),
                              top=[[int(x["idx"][i]), round(float(x["w"][i]), 3)] for i in order],
                              kind=None if a is None else H["families"][a[0]],
                              kind_said=None if a is None else a[1].strip(),
                              name=None if a is None else H["words"][a[2]],
                              name_said=None if a is None else a[3].strip()))
        shown.append(dict(name=name, ticks=ticks))
    data = dict(words=H["words"], family=H["family"], families=H["families"], xy=(xy / scale).round(4).tolist(),
                memory=[int(i) for i in S.memory], flights=shown)
    (out / "flight.json").write_text(json.dumps(data))
    log(f"wrote {out / 'flight.json'}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--harvest", type=Path, default=HERE / "runs" / "harvest.npz")
    p.add_argument("--out", type=Path, default=HERE / "runs")
    p.add_argument("--no-qwen", action="store_true")
    p.add_argument("--ticks", type=int, default=E.TICKS)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    H = load(a.harvest)
    lm = None
    if not a.no_qwen:
        from qwen import Lm
        lm = Lm(device=a.device)
    run(H, lm, a.out, a.ticks)
