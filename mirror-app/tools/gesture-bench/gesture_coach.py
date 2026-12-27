r"""Gesture coach: a live page for recording swipes at the mirror, numbers only.

Run on the PC that can reach the mirror:  python gesture_coach.py [name] [port]
Open http://<this PC's IP>:<port>/ on a laptop or phone. Press Start: shows random cues (swipe left / right, emperor sign, stay still, hands up) one at a time with a beep at GO,
shows where the camera sees motion, flashes each stroke the mirror's current engine counted or turned
away (with the reason), and saves every look with its phase label to mirror-panes\recordings\<name>.json.
The mirror key is read from Home Assistant's .storage over Samba, kept in this process, never sent to the page.
"""
import json, os, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MIRROR = "http://192.168.1.181:8099"
STORE = r"\\HOMEASSISTANT\config\.storage\glass_panes.displays"
HERE = os.path.dirname(os.path.abspath(__file__))
WORKBENCH = os.environ.get("GP_WORKBENCH", os.path.join(HERE, ".."))
OUTDIR = os.path.join(WORKBENCH, "mirror-panes", "recordings")
# Prompted coach (Dec 27): random cues, each gesture with an exact time, instead of minute-long phases. Every cue is a short
# "get ready" (1 s), then GO (2 s) in which the gesture is done once, then a short rest. Rows are labelled with the cue during its GO
# window and "rest" otherwise; the cue list (with wall-clock times) is saved too, so the training lines them up exactly.
CUES = {"left": ("Swipe LEFT", "toward your left, once", 18), "right": ("Swipe RIGHT", "toward your right, once", 18),
        "emperor": ("Emperor sign", "forearm up beside your head, two fingers up, twist", 10),
        "still": ("Stay still", "no gesture", 6), "decoy": ("Hands up, no sign", "wave, scratch your head, reach: anything but a gesture", 8)}
READY_S, GO_S, REST_S = 1.0, 2.0, 0.6


def make_schedule(seed=None):
    import random
    rnd = random.Random(seed)
    names = [n for n, (_, _, k) in CUES.items() for _ in range(k)]
    rnd.shuffle(names)
    sched, t = [], 3.0                                     # 3 s to get in place
    for n in names:
        sched.append({"cue": n, "ready": t, "go": t + READY_S, "end": t + READY_S + GO_S})
        t += READY_S + GO_S + REST_S
    return sched, t


SCHEDULE, TOTAL_S = make_schedule()
PHASES = [(n, 0, CUES[n][0], CUES[n][1]) for n in CUES]   # kept for the recording's "phases" list (cue names)


def find_key(o):
    if isinstance(o, dict):
        if "192.168.1.181" in json.dumps(o) and isinstance(o.get("key"), str) and o["key"]:
            return o["key"]
        for v in o.values():
            k = find_key(v)
            if k:
                return k
    elif isinstance(o, list):
        for v in o:
            k = find_key(v)
            if k:
                return k
    return None


KEY = find_key(json.load(open(STORE, encoding="utf-8")).get("data"))
if not KEY:
    sys.exit("mirror key not found")


def mget(path):
    r = urllib.request.Request(MIRROR + path, headers={"X-Glass-Panes-Key": KEY})
    with urllib.request.urlopen(r, timeout=8) as resp:
        return json.loads(resp.read().decode())


class State:
    lock = threading.Lock()
    running = False
    t0 = 0.0
    nxt = 0
    columns = None
    rows = []          # [label, wall_ms, *row]
    recent = []        # last rows for the live bar
    strokes_seen = 0
    events = []        # last stroke results for the page
    saved = None
    rich_on = False
    rich_next = 0
    rich = []          # [label, t_ms, mask, pose?] from the fork's /gesture/rich


S = State()


def phase_at(t):
    """(label, title, hint, seconds left in this step, go) at t seconds after Start."""
    if t < 3.0:
        return "rest", "Get in place", "first cue in a moment", 3.0 - t, False
    for c in SCHEDULE:
        title, hint, _ = CUES[c["cue"]]
        if t < c["go"]:
            return "rest", title, "get ready", c["go"] - t, False
        if t < c["end"]:
            return c["cue"], "GO: " + title, hint, c["end"] - t, True
    if t < TOTAL_S:
        return "rest", "", "", TOTAL_S - t, False
    return None, "Done", "saving the recording", 0, False


def poller(name):
    first = mget("/gesture/looks?from=0")
    S.nxt = first.get("total", first.get("next", 0))
    S.columns = first.get("columns")
    try:  # the gesture fork's research recorder (body points + motion mask); the built-in app answers 404
        mget("/gesture/research?on=1")
        S.rich_next = mget("/gesture/rich?from=0").get("total", 0)
        S.rich_on = True
    except Exception:
        S.rich_on = False
    try:
        S.strokes_seen = max([x.get("t_ms", 0) for x in mget("/gesture/strokes").get("strokes", [])] or [0])
    except Exception:
        S.strokes_seen = 0
    while True:
        time.sleep(0.5)
        t = time.time() - S.t0
        label = phase_at(t)[0]
        try:
            page = mget(f"/gesture/looks?from={S.nxt}")
            got = page.get("rows", [])
            S.nxt = page.get("next", S.nxt)
            st = mget("/gesture/strokes").get("strokes", [])
            if S.rich_on:
                rp = mget(f"/gesture/rich?from={S.rich_next}")
                S.rich_next = rp.get("next", S.rich_next)
                for r in rp.get("rows", []):
                    S.rich.append([label] + r)
        except Exception as ex:
            got, st = [], []
            print("poll error:", ex, flush=True)
        with S.lock:
            for r in got:
                S.rows.append([label, int(time.time() * 1000)] + r)
            S.recent = (S.recent + got)[-60:]
            new = [x for x in st if x.get("t_ms", 0) > S.strokes_seen and x.get("detector") != "up_down"]
            S.events = (S.events + new)[-12:]
            if st:
                S.strokes_seen = max(S.strokes_seen, max(x.get("t_ms", 0) for x in st))
        if label is None:
            break
    cues = [dict(c, go_wall_ms=int((S.t0 + c["go"]) * 1000), end_wall_ms=int((S.t0 + c["end"]) * 1000)) for c in SCHEDULE]
    out = {"name": name, "note": os.environ.get("GP_NOTE", ""), "phases": PHASES, "cues": cues, "prompted": True, "columns": ["label", "wall_ms"] + (S.columns or []),
           "rows": S.rows, "rich": S.rich, "strokes": mget("/gesture/strokes"), "gesture": mget("/gesture")}
    if S.rich_on:
        try:
            mget("/gesture/research?on=0")
        except Exception:
            pass
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, name + ".json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    S.saved = path
    S.running = False
    print("WROTE", path, len(S.rows), "looks", flush=True)


PAGE = """<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1"><title>Gesture coach</title>
<style>body{background:#000;color:#fff;font:18px system-ui;margin:0;padding:24px}#t{font-size:72px;font-weight:300}#h{color:#9a9a9a}
#c{font-size:96px;font-weight:200;color:#c9b37e}#bar{position:relative;height:60px;background:#111;margin:24px 0;border:1px solid #333}
#m{position:absolute;top:0;bottom:0;background:#c9b37e88}#p{position:absolute;top:0;bottom:0;width:4px;background:#fff}
#ev div{padding:4px 0;border-bottom:1px solid #222}.ok{color:#7fd17f}.no{color:#e08080}button{font-size:28px;padding:12px 32px}</style></head>
<body><div id=t>Ready</div><div id=h>Stand where you use the mirror, then press Start.</div><div id=c></div>
<div id=bar><div id=m></div><div id=p></div></div><div id=s></div><button id=go>Start</button><div id=ev></div>
<script>
const $=id=>document.getElementById(id);let ac=null;
function beep(){try{ac=ac||new AudioContext();const o=ac.createOscillator(),g=ac.createGain();o.frequency.value=880;g.gain.value=0.15;
o.connect(g);g.connect(ac.destination);o.start();o.stop(ac.currentTime+0.12)}catch(x){}}
$('go').addEventListener('click',()=>{beep();fetch('/start',{method:'POST'});$('go').style.display='none'});
async function tick(){try{const r=await fetch('/state');const s=await r.json();
$('t').textContent=s.title;$('h').textContent=s.hint;$('c').textContent=s.running?(s.done+' / '+s.of):'';
$('t').style.color=s.go?'#7fd17f':'#fff';if(s.go&&!window._go){beep()}window._go=s.go;
const L=s.look;if(L&&L.pos>=0){$('m').style.left=(L.lo/10)+'%';$('m').style.width=Math.max(0.5,(L.hi-L.lo)/10)+'%';$('p').style.left=(L.pos/10)+'%'}else{$('m').style.width='0'}
$('s').textContent=s.running?('looks recorded: '+s.n):(s.saved?('Saved: '+s.saved):'');
const ev=$('ev');ev.textContent='';for(const e of s.events.slice().reverse()){const d=document.createElement('div');
d.className=e.result==='swipe'?'ok':'no';d.textContent=(e.result==='swipe'?'COUNTED ':'rejected: '+e.result+'  ')+((e.dir>0||e.dir==='right')?'→':'←')+'  travel '+e.travel+'/1000  '+e.dur_ms+' ms';ev.appendChild(d)}}catch(x){}
setTimeout(tick,100)}tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/state":
            with S.lock:
                t = time.time() - S.t0 if S.running else 0
                name, title, hint, left, go = phase_at(t) if S.running else (None, "Ready" if not S.saved else "Done", "", 0, False)
                done = sum(1 for c in SCHEDULE if t >= c["end"]) if S.running else 0
                cols = S.columns or []
                look = None
                if S.recent and "pos" in cols:
                    r = S.recent[-1]
                    look = {"pos": r[cols.index("pos")], "lo": r[cols.index("lo")], "hi": r[cols.index("hi")]}
                ev = [{"result": e.get("result"), "dir": e.get("dir", 0), "travel": e.get("travel", 0),
                       "dur_ms": e.get("ms", 0)} for e in S.events]
                body = {"running": S.running, "title": title, "hint": hint, "left": left, "look": look, "go": go,
                        "done": done, "of": len(SCHEDULE),
                        "n": len(S.rows), "events": ev, "saved": S.saved}
            return self.send(200, json.dumps(body), "application/json")
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path == "/start" and not S.running:
            S.running = True
            S.t0 = time.time()
            threading.Thread(target=poller, args=(NAME,), daemon=True).start()
        self.send(200, "{}", "application/json")


if __name__ == "__main__":
    NAME = sys.argv[1] if len(sys.argv) > 1 else time.strftime("coach-%Y%m%d-%H%M%S")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    print(f"Gesture coach on port {port}; recording name '{NAME}'", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
