#!/usr/bin/env python3
"""Score the mirror's own live decisions on a prompted coach recording: python score_live.py recordings/<name>.json

Uses the stroke log the coach saved (/gesture/strokes, detector "model": what the app's trained engine decided) and the cue list,
lined up by the looks' clocks exactly as train_motion.py does. Per cue: counted the right way, the wrong way, or not at all; plus
swipes it counted outside any cue."""
import json, sys

d = json.load(open(sys.argv[1]))
cols = d["columns"]; ti = cols.index("t_ms")
offset = min(r[1] - (r[ti] & 0x7fffffff) for r in d["rows"])
st = d.get("strokes"); rows = st.get("strokes", []) if isinstance(st, dict) else st
swipes = [s for s in rows if s.get("detector") == "model" and s.get("result") == "swipe"]
judged = [s for s in rows if s.get("detector") == "model"]
cues = d["cues"]
first, last = cues[0]["go_wall_ms"] - 3000, cues[-1]["end_wall_ms"] + 2000
res = {}
used = set()
for k, c in enumerate(cues):
    r = res.setdefault(c["cue"], {"cues": 0, "right": 0, "wrong": 0, "fired": 0}); r["cues"] += 1
    hits = [i for i, s in enumerate(swipes) if c["go_wall_ms"] - 300 <= s["t_ms"] + offset <= c["end_wall_ms"] + 2500 and i not in used]
    if not hits:
        continue
    i = hits[0]; used.add(i); dirn = swipes[i]["dir"]
    if c["cue"] in ("left", "right"):
        r["right" if dirn == c["cue"] else "wrong"] += 1
    else:
        r["fired"] += 1
stray = sum(1 for i, s in enumerate(swipes) if i not in used and first <= s["t_ms"] + offset <= last)
print(f"strokes the engine judged in the session: {sum(1 for s in judged if first <= s['t_ms'] + offset <= last)}, swipes: {len(swipes)}")
print(f"{'cue':8} {'cues':>5} {'right dir':>10} {'wrong dir':>10} {'false swipe':>12}")
for n, r in res.items():
    print(f"{n:8} {r['cues']:>5} {r['right']:>10} {r['wrong']:>10} {r['fired']:>12}")
print("swipes outside any cue:", stray)
