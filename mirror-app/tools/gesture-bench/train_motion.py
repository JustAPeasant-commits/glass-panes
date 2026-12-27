#!/usr/bin/env python3
"""
Motion-based swipe model for the fork (stdlib only), scored on a coach recording.

    python train_motion.py recordings/table-distance-3.json [--out model.json]

The body model only reads about 4 looks a second on the Mirror, too few for a quick swipe. The motion grid comes with every camera
look (about 8 a second), so this model works from it: which of the 32 x 24 squares changed in each look (the research rows' mask).

A stroke is a run of looks in which at least MIN_SQ squares changed (one quiet look may sit inside it). Each stroke becomes features:
how long it lasted, how much changed, and where the changes' middle was and went, along both picture axes (start, end, travel,
spread, the first third against the last third). Two small logistic models learn from them: "is this a swipe" (every stroke in the
left/right phases counts as one, every stroke in none/emperor/hand_none does not) and "left or right" (from the phase). Scoring is
two-fold by time, as in train_gestures.py: each phase is cut in half; train on one half of every phase, count in the other.

Ben did about 30 swipes in each swipe phase of table-distance-3 (his estimate), so a good model counts about 30 there and about 0
in the others.
"""
import json, math, sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from train_gestures import train_lr, predict

GW, GH = 32, 24
MIN_SQ = 8


def bits(hexmask):
    v = []
    for ch in hexmask:
        n = int(ch, 16)
        v += [(n >> 3) & 1, (n >> 2) & 1, (n >> 1) & 1, n & 1]
    return v


def looks(d):
    out = []
    for row in d["rich"]:
        if len(row) < 3 or not isinstance(row[2], str):
            continue
        b = bits(row[2])
        on = [i for i, x in enumerate(b[:GW * GH]) if x]
        if on:
            cx = sum(i % GW for i in on) / len(on) / (GW - 1)
            cy = sum(i // GW for i in on) / len(on) / (GH - 1)
        else:
            cx = cy = None
        out.append({"label": row[0], "t": row[1], "n": len(on), "cx": cx, "cy": cy})
    out.sort(key=lambda q: q["t"])
    return out


def strokes(lk):
    res, cur, quiet = [], [], 0
    for q in lk:
        if q["n"] >= MIN_SQ:
            cur.append(q); quiet = 0
        elif cur:
            quiet += 1
            if quiet >= 2:
                res.append(cur); cur = []; quiet = 0
    if cur:
        res.append(cur)
    return [s for s in res if len(s) >= 2]


def feats(s):
    n = len(s)
    third = max(1, n // 3)
    f = [n, (s[-1]["t"] - s[0]["t"]) / 1000.0, sum(q["n"] for q in s) / n, max(q["n"] for q in s) / (GW * GH)]
    for ax in ("cx", "cy"):
        v = [q[ax] for q in s]
        early = sum(v[:third]) / third; late = sum(v[-third:]) / third
        f += [v[0], v[-1], v[-1] - v[0], max(v) - min(v), late - early,
              (v[min(n - 1, max(1, n // 2))] - v[0])]          # first half's travel: the swipe, before any return
        # the fastest sweep, signed (per second, eased over two looks), and which extreme came first
        vel = [(v[i + 2] - v[i]) / max(0.05, (s[i + 2]["t"] - s[i]["t"]) / 1000.0) for i in range(n - 2)] or [0.0]
        fast = max(vel, key=abs)
        f += [fast, max(vel), min(vel), (v.index(max(v)) - v.index(min(v))) / n]
    return f


def halves(items):
    b = {}
    for it in items:
        lab, t = it[0], it[1]
        lo, hi = b.get(lab, (t, t)); b[lab] = (min(lo, t), max(hi, t))
    return [0 if t < sum(b[lab]) / 2 else 1 for lab, t, *_ in items]


def prompted(d, lk, st, out):
    """Score on a prompted recording: every cue has its exact GO window, so each one is a hit, a miss or a wrong direction."""
    cols = d["columns"]
    ti = cols.index("t_ms")
    offset = min(r[1] - r[ti] for r in d["rows"])          # wall_ms - mirror ms; rows arrive late, so the smallest is the truest
    cues = d["cues"]
    def cue_of(t_mirror):
        w = t_mirror + offset
        for k, c in enumerate(cues):
            if c["go_wall_ms"] - 300 <= w <= c["end_wall_ms"] + 500:
                return k
        return None
    items = []
    for s_ in st:
        k = cue_of(s_[0]["t"])
        items.append((k, cues[k]["cue"] if k is not None else "rest", feats(s_)))
    print(f"strokes: {len(items)}, inside a cue window: {sum(1 for k, *_ in items if k is not None)}")
    res = {n: {"cues": 0, "hit": 0, "wrong_dir": 0, "fired": 0} for n in sorted({c["cue"] for c in cues})}
    rest_fired, models = 0, []
    for fold in (0, 1):
        tr = [(f, lab) for k, lab, f in items if (k if k is not None else hash(round(f[1], 3))) % 2 != fold]
        sw = train_lr([f for f, _ in tr], [1 if lab in ("left", "right") else 0 for _, lab in tr])
        lrs = [(f, lab) for f, lab in tr if lab in ("left", "right")]
        dr = train_lr([f for f, _ in lrs], [1 if lab == "left" else 0 for _, lab in lrs]) if len(lrs) >= 6 else None
        models.append({"swipe": sw, "left": dr})
        got = {}
        for k, lab, f in items:
            if (k if k is not None else hash(round(f[1], 3))) % 2 != fold:
                continue
            if predict(sw, f) >= 0.5:
                dirn = "left" if dr and predict(dr, f) >= 0.5 else "right"
                if k is None:
                    rest_fired += 1
                elif cues[k]["cue"] == "move":
                    got[k] = got.get(k, 0) + 1 if isinstance(got.get(k, 0), int) else 1
                elif k not in got:
                    got[k] = dirn
        for k, c in enumerate(cues):
            if k % 2 != fold:
                continue
            r = res[c["cue"]]; r["cues"] += 1
            if k in got:
                if c["cue"] in ("left", "right"):
                    r["hit" if got[k] == c["cue"] else "wrong_dir"] += 1
                else:
                    r["fired"] += got[k] if isinstance(got[k], int) else 1
    print(f"\n{'cue':8} {'cues':>5} {'right dir':>10} {'wrong dir':>10} {'false swipes':>12}")
    for n, r in res.items():
        print(f"{n:8} {r['cues']:>5} {r['hit']:>10} {r['wrong_dir']:>10} {r['fired']:>12}")
    print(f"swipes counted between cues (rest): {rest_fired}")
    if out:
        # the model the app ships: trained on every stroke (the scores above are from the held-out halves)
        sw = train_lr([f for _, _, f in items], [1 if lab in ("left", "right") else 0 for _, lab, _ in items])
        lrs = [(f, lab) for _, lab, f in items if lab in ("left", "right")]
        dr = train_lr([f for f, _ in lrs], [1 if lab == "left" else 0 for _, lab in lrs])
        json.dump({"min_sq": MIN_SQ, "grid": [GW, GH], "trained_on": d.get("name"), "model": {"swipe": sw, "left": dr}},
                  open(out, "w"))
        print("app model (all strokes) written to", out)


def main():
    d = json.load(open(sys.argv[1]))
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    phases = [p[0] for p in d["phases"]]
    lk = looks(d)
    st = strokes(lk)
    if d.get("prompted"):
        return prompted(d, lk, st, out)
    items = [(s[0]["label"], s[0]["t"], feats(s)) for s in st]
    half = halves(items)
    secs = (lk[-1]["t"] - lk[0]["t"]) / 1000 if lk else 0
    print(f"looks: {len(lk)} over {secs:.0f} s ({len(lk) / max(1, secs):.1f}/s); strokes: {len(st)}")
    per = {}
    for lab, *_ in items:
        per[lab] = per.get(lab, 0) + 1
    print("raw strokes per phase:", per)
    counts, models = {}, []
    for fold in (0, 1):
        tr = [(f, lab) for (lab, t, f), h in zip(items, half) if h != fold and lab in phases and lab != "mix"]
        if len(tr) < 10:
            print("too few strokes to train"); return
        sw = train_lr([f for f, _ in tr], [1 if lab in ("left", "right") else 0 for _, lab in tr])
        lr_set = [(f, lab) for f, lab in tr if lab in ("left", "right")]
        dr = train_lr([f for f, _ in lr_set], [1 if lab == "left" else 0 for _, lab in lr_set]) if len(lr_set) >= 6 else None
        models.append({"swipe": sw, "left": dr})
        for (lab, t, f), h in zip(items, half):
            if h != fold:
                continue
            if predict(sw, f) >= 0.5:
                dirn = "L" if dr and predict(dr, f) >= 0.5 else "R"
                c = counts.setdefault(lab, {"L": 0, "R": 0}); c[dirn] += 1
    print("\nswipes counted per phase (two-fold, unseen half each time)")
    print(f"{'phase':10} {'raw':>5} {'model L/R':>10}")
    for ph in phases:
        c = counts.get(ph, {"L": 0, "R": 0})
        print(f"{ph:10} {per.get(ph, 0):>5} {c['L']:>4}/{c['R']:<5}")
    print("\nwanted (Ben's estimate): left ~30/0, right 0/~30, none 0/0, emperor 0/0, hand_none 0/0, mix: a mixture")
    if out:
        json.dump({"min_sq": MIN_SQ, "grid": [GW, GH], "models": models}, open(out, "w"))
        print("model written to", out)


if __name__ == "__main__":
    main()
