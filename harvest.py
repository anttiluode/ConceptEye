"""Read every word's hidden states once. GPU about a minute (CPU works, slower).

    python harvest.py                 writes runs/harvest.npz (about 10 MB)

For each word of words.py that is one token in "Item: <word>": its state at that position at the
embedding and after blocks 0..12 (the write-back band). Words that are not single tokens are dropped
and listed. Families keep their first KEEP members.
"""

import argparse
import json
from pathlib import Path
import numpy as np

import words as W

OUT = Path(__file__).parent / "runs" / "harvest.npz"


def harvest(lm, out=OUT, log=print):
    kept, dropped, names = {}, {}, {}
    for fam, (alias, members) in W.FAMILIES.items():
        ok = [w for w in members if lm.slot(w)[1] is not None]
        dropped[fam] = [w for w in members if w not in ok]
        name_ids = {a: lm.word_ids(a) for a in alias}
        if len(ok) >= W.KEEP and any(name_ids.values()):
            kept[fam] = ok[:W.KEEP]
            names[fam] = sorted({i for v in name_ids.values() for i in v})
        else:
            log(f"  family {fam} skipped: {len(ok)} single-token members, name ids {name_ids}")
    words = [w for fam in kept for w in kept[fam]]
    family = [fam for fam in kept for _ in kept[fam]]
    log(f"{len(kept)} families, {len(words)} words. Reading states ...")
    T = np.stack([lm.track(w) for w in words]).astype(np.float16)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, tracks=T, words=np.array(words), family=np.array(family),
                        families=np.array(list(kept)), band=np.array(list(lm.band)),
                        name_ids=np.array(json.dumps(names)),
                        word_ids=np.array(json.dumps({w: lm.word_ids(w) for w in words})),
                        dropped=np.array(json.dumps(dropped)))
    log(f"wrote {out}  tracks {T.shape}")
    return out


if __name__ == "__main__":
    from qwen import Lm
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--device", default=None)
    a = p.parse_args()
    harvest(Lm(device=a.device), a.out)
