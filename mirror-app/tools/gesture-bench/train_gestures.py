#!/usr/bin/env python3
"""
Train and score the fork's gesture model on a coach recording (stdlib only, no numpy needed).

    python train_gestures.py recordings/table-distance-3.json [--out model.json]

The recording's "rich" rows hold the body points the mirror saw (MoveNet, 17 points, thousandths of the upright picture, score in
hundredths) and the coach phase each look was taken in. From them:

  swipes   An "event" is a moment the wrist moves sideways fastest (a local peak of its speed). Each event becomes a feature
           vector: the wrist's and elbow's path over the 1.2 s round it, in shoulder widths, relative to the shoulders' middle, plus
           how much the body itself moved. Labels come from the phase: in "left"/"right" the event moving the phase's way is that
           swipe and the one moving back is the arm returning (no swipe); every event in the other phases is no swipe. The mix
           phase has no labels and is only counted.
  emperor  Each look with a raised forearm (wrist above its elbow) becomes a pose vector of that arm and the head; positive in the
           "emperor" phase, negative everywhere else. A sign counts when it holds for 2 looks in a row.

Scoring is two-fold by time: each phase is cut in half, the model is trained on one half of every phase and counts gestures in
the other, then the other way round. Reported per phase: how many swipes / signs each method counted. Ben was asked for about
10 swipes per swipe phase and about 8 signs; "none"-type phases should count 0.

Method compared: "rule" (a wrist travelling more than 1.0 shoulder widths in one event) and "model" (logistic regression over the
event features). The current engine's own count comes from the recording's stroke log.
"""
import json, math, sys, random

L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, NOSE, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 0, 11, 12
MIN_SCORE = 30
WIN_MS = 1200
STEPS = 7


def load(path):
    d = json.load(open(path))
    looks = []
    for row in d["rich"]:
        label, extra = row[0], row[3:]
        pose = next((x for x in extra if isinstance(x, list) and len(x) == 53), None)
        if pose is None:
            continue
        t = pose[0]
        p = pose[2:]
        pts = [(p[k * 3], p[k * 3 + 1], p[k * 3 + 2]) for k in range(17)]
        looks.append((label, t, pts))
    looks.sort(key=lambda x: x[1])
    # drop repeats of one pose look (a pose can be attached to the next motion row only once, but be safe)
    out, last = [], None
    for lk in looks:
        if lk[1] != last:
            out.append(lk)
        last = lk[1]
    return d, out


def body(pts):
    """Shoulders' middle and width (thousandths), or None when a shoulder isn't clear."""
    a, b = pts[L_SH], pts[R_SH]
    if a[2] < MIN_SCORE or b[2] < MIN_SCORE:
        return None
    w = math.hypot(a[0] - b[0], a[1] - b[1])
    if w < 8:
        return None
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, w)


def frames(looks):
    """Looks with a clear body, normalised: each point as (x, y) in shoulder widths from the shoulders' middle, plus score."""
    out, width = [], None
    for label, t, pts in looks:
        b = body(pts)
        if b is None:
            continue
        cx, cy, w = b
        width = w if width is None else width * 0.8 + w * 0.2          # eased, so one bad look doesn't rescale everything
        n = [((x - cx) / width, (y - cy) / width, s) for x, y, s in pts]
        out.append({"label": label, "t": t, "n": n, "cx": cx / width, "cy": cy / width, "w": width})
    return out


def interp(fr, t, get):
    """Value of get(frame) at time t, linear between the looks round it."""
    if t <= fr[0]["t"]:
        return get(fr[0])
    for a, b in zip(fr, fr[1:]):
        if a["t"] <= t <= b["t"]:
            if b["t"] == a["t"]:
                return get(a)
            f = (t - a["t"]) / (b["t"] - a["t"])
            va, vb = get(a), get(b)
            return va + (vb - va) * f
    return get(fr[-1])


def events(fr):
    """Moments a wrist moves sideways fastest: (index, wrist, signed speed). Wrists must be clear and above the hips."""
    ev = []
    for wr in (L_WR, R_WR):
        sp = [0.0] * len(fr)
        for i in range(1, len(fr)):
            a, b = fr[i - 1], fr[i]
            dt = (b["t"] - a["t"]) / 1000.0
            if dt <= 0 or dt > 0.6:
                continue
            pa, pb = a["n"][wr], b["n"][wr]
            if pa[2] < MIN_SCORE or pb[2] < MIN_SCORE:
                continue
            hip = b["n"][L_HIP if wr == L_WR else R_HIP]
            if hip[2] >= MIN_SCORE and pb[1] > hip[1]:
                continue                                            # hanging arm
            sp[i] = ((pb[0] + b["cx"]) - (pa[0] + a["cx"])) / dt   # in the picture, body drift included (taken out in features)
        for i in range(1, len(fr) - 1):
            if abs(sp[i]) >= 0.8 and abs(sp[i]) >= abs(sp[i - 1]) and abs(sp[i]) > abs(sp[i + 1]):
                ev.append((i, wr, sp[i]))
    ev.sort(key=lambda e: fr[e[0]]["t"])
    return ev


def features(fr, i, wr):
    t0 = fr[i]["t"] - WIN_MS / 2
    el = L_EL if wr == L_WR else R_EL
    f = []
    ts = [t0 + k * WIN_MS / (STEPS - 1) for k in range(STEPS)]
    for joint in (wr, el):
        xs = [interp(fr, t, lambda q: q["n"][joint][0]) for t in ts]
        ys = [interp(fr, t, lambda q: q["n"][joint][1]) for t in ts]
        f += [x - xs[0] for x in xs[1:]] + [y - ys[0] for y in ys[1:]] + [xs[0], ys[0]]
    drift = [interp(fr, t, lambda q: q["cx"]) for t in ts]
    f += [drift[-1] - drift[0], max(drift) - min(drift)]
    travel = f[STEPS - 2]                                         # wrist x at the end minus the start
    f += [abs(travel), 1.0 if wr == R_WR else 0.0]
    return f, travel - (drift[-1] - drift[0])


def sigmoid(z):
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def train_lr(X, y, l2=0.02, epochs=400, lr=0.3, seed=1):
    n = len(X[0])
    mu = [sum(x[j] for x in X) / len(X) for j in range(n)]
    sd = [max(1e-6, math.sqrt(sum((x[j] - mu[j]) ** 2 for x in X) / len(X))) for j in range(n)]
    Z = [[(x[j] - mu[j]) / sd[j] for j in range(n)] for x in X]
    w = [0.0] * n
    b = 0.0
    pos = max(1, sum(y)); neg = max(1, len(y) - sum(y))
    cw = {1: len(y) / (2 * pos), 0: len(y) / (2 * neg)}            # balance the classes
    rnd = random.Random(seed)
    idx = list(range(len(Z)))
    for _ in range(epochs):
        rnd.shuffle(idx)
        gw = [0.0] * n; gb = 0.0
        for k in idx:
            p = sigmoid(sum(wj * zj for wj, zj in zip(w, Z[k])) + b)
            e = (p - y[k]) * cw[y[k]]
            for j in range(n):
                gw[j] += e * Z[k][j]
            gb += e
        m = len(Z)
        w = [wj - lr * (g / m + l2 * wj) for wj, g in zip(w, gw)]
        b -= lr * gb / m
    return {"mu": mu, "sd": sd, "w": w, "b": b}


def predict(m, x):
    return sigmoid(sum(wj * (xj - mu) / sd for wj, xj, mu, sd in zip(m["w"], x, m["mu"], m["sd"])) + m["b"])


def halves(fr):
    """Which half of its phase each frame is in (0 or 1)."""
    bounds = {}
    for q in fr:
        lo, hi = bounds.get(q["label"], (q["t"], q["t"]))
        bounds[q["label"]] = (min(lo, q["t"]), max(hi, q["t"]))
    return [0 if q["t"] < sum(bounds[q["label"]]) / 2 else 1 for q in fr]


def main():
    path = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    d, looks = load(path)
    fr = frames(looks)
    half = halves(fr)
    phases = [p[0] for p in d["phases"]]
    print(f"looks with pose: {len(looks)}, with a clear body: {len(fr)}")

    # which way is "left" in the picture: the sign of the events' travel in the left phase
    ev = events(fr)
    feats = [(i, wr, *features(fr, i, wr)) for i, wr, _ in ev]
    tl = [tr for i, wr, f, tr in feats if fr[i]["label"] == "left" and abs(tr) > 0.5]
    left_sign = 1 if sum(1 for v in tl if v > 0) > len(tl) / 2 else -1
    print(f"events: {len(ev)}; 'left' moves {'+' if left_sign > 0 else '-'}u in the picture ({len(tl)} left-phase moves)")

    def truth(i, tr):
        lab = fr[i]["label"]
        if lab == "left":
            return 1 if tr * left_sign > 0 else 0
        if lab == "right":
            return 1 if tr * left_sign < 0 else 0
        return 0

    labelled = [(i, wr, f, tr) for i, wr, f, tr in feats if fr[i]["label"] in phases and fr[i]["label"] != "mix"]
    counts = {"rule": {}, "model": {}}
    models = []
    for fold in (0, 1):
        tr_set = [(f, truth(i, t)) for i, wr, f, t in labelled if half[i] != fold]
        if len(tr_set) < 10 or sum(y for _, y in tr_set) < 3:
            print(f"fold {fold}: too few labelled swipe events to train ({len(tr_set)})"); continue
        model = train_lr([f for f, _ in tr_set], [y for _, y in tr_set])
        models.append(model)
        last = {"rule": (-1e9, ""), "model": (-1e9, "")}
        for i, wr, f, t in feats:
            if half[i] != fold:
                continue
            lab = fr[i]["label"]
            tm = fr[i]["t"]
            dirn = "L" if t * left_sign > 0 else "R"
            for meth, ok in (("rule", abs(t) >= 1.0), ("model", predict(model, f) >= 0.5)):
                lt, ld = last[meth]
                # one count per stroke (900 ms), and the arm coming back the other way within 1.4 s is not a swipe
                if ok and tm - lt >= 900 and not (ld and ld != dirn and tm - lt < 1400):
                    last[meth] = (tm, dirn)
                    c = counts[meth].setdefault(lab, {"L": 0, "R": 0})
                    c[dirn] += 1

    # emperor: per-look pose of the raised arm
    def arm_vec(q, wr):
        el = L_EL if wr == L_WR else R_EL
        sh = L_SH if wr == L_WR else R_SH
        n = q["n"]
        if n[wr][2] < MIN_SCORE or n[el][2] < MIN_SCORE or n[wr][1] >= n[el][1]:
            return None
        v = [n[wr][0], n[wr][1], n[el][0], n[el][1], n[wr][0] - n[el][0], n[wr][1] - n[el][1], n[sh][0], n[sh][1]]
        v += [n[NOSE][0], n[NOSE][1]] if n[NOSE][2] >= MIN_SCORE else [0.0, -1.0]
        v += [1.0 if wr == R_WR else 0.0]
        return v

    emp = {}
    emp_models = []
    for fold in (0, 1):
        X, y = [], []
        for k, q in enumerate(fr):
            if half[k] == fold or q["label"] == "mix":
                continue
            for wr in (L_WR, R_WR):
                v = arm_vec(q, wr)
                if v:
                    X.append(v); y.append(1 if q["label"] == "emperor" else 0)
        if sum(y) < 5:
            break
        m = train_lr(X, y)
        emp_models.append(m)
        run, last = 0, -1e9
        for k, q in enumerate(fr):
            if half[k] != fold:
                continue
            hit = any(v and predict(m, v) >= 0.5 for v in (arm_vec(q, L_WR), arm_vec(q, R_WR)))
            run = run + 1 if hit else 0
            if run == 2 and q["t"] - last >= 1500:
                last = q["t"]
                emp[q["label"]] = emp.get(q["label"], 0) + 1

    st = d.get("strokes")
    srows = st.get("strokes", []) if isinstance(st, dict) else (st or [])
    took = [s for s in srows if isinstance(s, dict) and s.get("result") == "swipe"]
    print(f"\ncurrent engine's stroke log (whole session incl. before Start): {len(srows)} strokes, {len(took)} counted as swipes")

    print("\nswipes counted per phase (two-fold, unseen half each time; L/R = direction)")
    print(f"{'phase':10} {'rule L/R':>10} {'model L/R':>10} {'emperor':>8}")
    for ph in phases:
        r = counts["rule"].get(ph, {"L": 0, "R": 0}); m = counts["model"].get(ph, {"L": 0, "R": 0})
        print(f"{ph:10} {r['L']:>4}/{r['R']:<5} {m['L']:>4}/{m['R']:<5} {emp.get(ph, 0):>8}")
    print("\nwanted: left ~10/0, right 0/~10, none 0/0, emperor 0/0 and ~8 signs, hand_none 0 signs, mix: about as many as Ben did")

    if out:
        json.dump({"left_sign": left_sign, "swipe": models, "emperor": emp_models,
                   "features": {"win_ms": WIN_MS, "steps": STEPS, "min_score": MIN_SCORE}}, open(out, "w"))
        print("model written to", out)


if __name__ == "__main__":
    main()
