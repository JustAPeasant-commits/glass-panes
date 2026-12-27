r"""Gesture coach v2 (Dec 27): see what the mirror sees, and record gestures at your own pace.

Run on the PC that can reach the mirror:   python gesture_coach.py [name] [port]
Open http://<this PC's IP>:<port>/ on a laptop or phone.

Live, from the moment it starts (no Start needed):
  - the mirror's view as a mirror image: your stick figure (the 17 body points the pose model found), the squares of the motion
    grid that changed in the last look, and finger points when a hand was read;
  - every decision the trained swipe engine makes, with how sure it was (swipe or not, left or right);
  - brightness, camera looks per second, body looks per second.

Record (press Record, or the R key): random cues, one at a time. Each cue waits for you: a swipe cue moves on as soon as the
engine has judged your movement (or after 3 s), a still/hand cue after 2 s. Every cue shows what the engine made of it right away.
Space pauses, Backspace throws away the last cue (if you fluffed it). About 3 minutes for 50 cues, including two 20 s rounds of just moving around.

Saved to mirror-panes\recordings\<name>.json: every look, every research row (body points, motion mask, hand points), the cue list
with its exact times and the engine's verdict for each, and the stroke log. The mirror key is read from Home Assistant's .storage
over Samba (or GP_KEY for a test), kept in this process, never sent to the page. Numbers only: no picture leaves the mirror.
"""
import atexit, json, os, random, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MIRROR = os.environ.get("GP_MIRROR", "http://192.168.1.181:8099")
STORE = r"\\HOMEASSISTANT\config\.storage\glass_panes.displays"
HERE = os.path.dirname(os.path.abspath(__file__))
WORKBENCH = os.environ.get("GP_WORKBENCH", os.path.join(HERE, ".."))
OUTDIR = os.path.join(WORKBENCH, "mirror-panes", "recordings")

CUES = {"left": ("Swipe LEFT", "toward your left, once", 15), "right": ("Swipe RIGHT", "toward your right, once", 15),
        "emperor": ("Emperor sign", "forearm up beside your head, two fingers up, twist", 8),
        "still": ("Stay still", "no gesture", 4), "decoy": ("Hands, no swipe", "wave, scratch your head, reach: anything but a swipe", 6),
        "move": ("Move around, NO swipes", "20 s: shift, step, stretch, gesture while talking, turn, walk a step: normal life", 2)}
MOVE_S = 20.0        # a "move" cue lasts this long (lots of everyday movement the engine must not take for a swipe)
READY_S = 0.7        # cue shown before GO
SWIPE_MAX_S = 3.0    # a swipe cue moves on after the engine's verdict, or this long after GO
HOLD_S = 2.0         # still / decoy / emperor cues last this long
RESULT_S = 0.6       # the verdict stays up before the next cue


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


KEY = os.environ.get("GP_KEY") or find_key(json.load(open(STORE, encoding="utf-8")).get("data"))
if not KEY:
    sys.exit("mirror key not found")


def mget(path):
    r = urllib.request.Request(MIRROR + path, headers={"X-Glass-Panes-Key": KEY})
    with urllib.request.urlopen(r, timeout=8) as resp:
        return json.loads(resp.read().decode())


def now_ms():
    return int(time.time() * 1000)


class S:
    lock = threading.Lock()
    columns = None
    rot = 270
    mirrored = False
    looks_next = rich_next = 0
    strokes_seen = 0
    pose = None            # [t, ms, 17*(u,v,s)]
    pose_wall = 0
    hand = None
    mask = ""
    rates = []             # (wall_ms, kind) for looks/s and pose/s
    brightness = -1
    verdicts = []          # recent engine verdicts for the page
    # recording
    rec = False
    paused = False
    name = None
    rows = []
    rich = []
    strokes = []
    cues = []
    idx = -1
    phase = "idle"         # idle | ready | go | result | done
    phase_at = 0.0
    go_wall = 0
    result = None
    saved = None
    offset = None          # wall_ms - mirror t_ms (smallest seen)
    err = ""


def label_now():
    if S.rec and S.phase in ("go", "result") and 0 <= S.idx < len(S.cues):
        return S.cues[S.idx]["cue"]
    return "rest"


def poll():
    first = mget("/gesture/looks?from=0")
    S.looks_next = first.get("total", first.get("next", 0))
    S.columns = first.get("columns")
    g = mget("/gesture")
    S.rot = int(g.get("rotation", g.get("rot", 270)) or 270)
    S.mirrored = bool(g.get("mirrored", False))
    mget("/gesture/research?on=1")
    S.rich_next = mget("/gesture/rich?from=0").get("total", 0)
    try:
        S.strokes_seen = max([x.get("t_ms", 0) for x in mget("/gesture/strokes").get("strokes", [])] or [0])
    except Exception:
        pass
    n = 0
    while True:
        time.sleep(0.15)
        n += 1
        try:
            lp = mget(f"/gesture/looks?from={S.looks_next}")
            rp = mget(f"/gesture/rich?from={S.rich_next}")
            sp = mget("/gesture/strokes").get("strokes", []) if n % 2 == 0 else []
            S.err = ""
        except Exception as ex:
            S.err = str(ex)
            time.sleep(1)
            continue
        w = now_ms()
        with S.lock:
            S.looks_next = lp.get("next", S.looks_next)
            S.rich_next = rp.get("next", S.rich_next)
            ti = S.columns.index("t_ms") if S.columns and "t_ms" in S.columns else 0
            bi = S.columns.index("brightness") if S.columns and "brightness" in S.columns else None
            for r in lp.get("rows", []):
                off = w - (r[ti] & 0x7fffffff)
                S.offset = off if S.offset is None else min(S.offset, off)
                S.rates.append((w, "look"))
                if bi is not None:
                    S.brightness = r[bi]
                if S.rec:
                    S.rows.append([label_now(), w] + r)
            for r in rp.get("rows", []):
                if len(r) >= 2 and isinstance(r[1], str):
                    S.mask = r[1]
                for j, x in enumerate(r[2:], 2):
                    if isinstance(x, list) and len(x) == 53:
                        S.pose = x; S.pose_wall = w; S.rates.append((w, "pose"))
                    if x == "hand" and j + 1 < len(r):
                        S.hand = r[j + 1]
                if S.rec:
                    S.rich.append([label_now()] + r)
            new = sorted([x for x in sp if x.get("t_ms", 0) > S.strokes_seen], key=lambda x: x.get("t_ms", 0))
            for x in new:
                S.strokes_seen = max(S.strokes_seen, x.get("t_ms", 0))
                x = dict(x, wall_ms=(x["t_ms"] + S.offset) if S.offset is not None else w)
                S.verdicts = (S.verdicts + [x])[-10:]
                if S.rec:
                    S.strokes.append(x)
                    on_verdict(x)
            S.rates = [r for r in S.rates if w - r[0] < 3000]
            step(w)


def on_verdict(x):
    """A verdict from the engine during a cue: a swipe cue takes the first verdict after GO as its answer."""
    if S.phase != "go" or S.paused:
        return
    c = S.cues[S.idx]
    if x.get("wall_ms", 0) < S.go_wall - 300:
        return
    if c.get("verdict") is None:
        c["verdict"] = {k: x.get(k) for k in ("result", "dir", "p_swipe", "p_left", "looks", "ms", "t_ms")}
    c.setdefault("verdicts", []).append({k: x.get(k) for k in ("result", "dir", "p_swipe", "p_left", "looks", "ms", "t_ms")})
    if c["cue"] in ("left", "right") and x.get("result") == "swipe":
        finish_cue(now_ms())


def finish_cue(w):
    c = S.cues[S.idx]
    c["end_wall_ms"] = w
    v = c.get("verdict")
    if c["cue"] in ("left", "right"):
        if v and v.get("result") == "swipe":
            c["outcome"] = "right" if v.get("dir") == c["cue"] else "wrong_dir"
        else:
            c["outcome"] = "missed"
    else:
        n = sum(1 for x in c.get("verdicts", []) if x.get("result") == "swipe")
        c["outcome"] = "false_swipe" if n else "ok"
        c["false_swipes"] = n
    S.phase, S.phase_at, S.result = "result", time.time(), c["outcome"]


def step(w):
    if not S.rec or S.paused:
        return
    t = time.time()
    if S.phase == "ready" and t - S.phase_at >= READY_S:
        S.phase, S.phase_at, S.go_wall = "go", t, w
        S.cues[S.idx]["go_wall_ms"] = w
    elif S.phase == "go":
        c = S.cues[S.idx]
        limit = SWIPE_MAX_S if c["cue"] in ("left", "right") else MOVE_S if c["cue"] == "move" else HOLD_S
        if t - S.phase_at >= limit:
            finish_cue(w)
    elif S.phase == "result" and t - S.phase_at >= RESULT_S:
        next_cue()


def next_cue():
    S.idx += 1
    if S.idx >= len(S.cues):
        S.phase = "done"
        threading.Thread(target=save, daemon=True).start()
        return
    S.phase, S.phase_at, S.result = "ready", time.time(), None


def start(name):
    names = [n for n, (_, _, k) in CUES.items() for _ in range(k)]
    random.shuffle(names)
    with S.lock:
        S.name, S.rows, S.rich, S.strokes, S.saved = name, [], [], [], None
        S.cues = [{"cue": n} for n in names]
        S.idx, S.rec, S.paused = -1, True, False
        next_cue()


def save():
    with S.lock:
        S.rec = False
        cues = [c for c in S.cues if "go_wall_ms" in c and "end_wall_ms" in c and not c.get("dropped")]
        out = {"name": S.name, "coach": 2, "note": os.environ.get("GP_NOTE", ""), "prompted": True,
               "phases": [[n, 0, CUES[n][0], CUES[n][1]] for n in CUES], "cues": cues, "offset_ms": S.offset,
               "columns": ["label", "wall_ms"] + (S.columns or []), "rows": S.rows, "rich": S.rich,
               "strokes": S.strokes, "rot": S.rot, "mirrored": S.mirrored}
    try:
        out["gesture"] = mget("/gesture")
    except Exception:
        pass
    os.makedirs(OUTDIR, exist_ok=True)
    path = os.path.join(OUTDIR, S.name + ".json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    S.saved = path
    print("WROTE", path, len(out["rows"]), "looks,", len(cues), "cues", flush=True)


def research_off():
    try:
        mget("/gesture/research?on=0")
    except Exception:
        pass


PAGE = r"""<!doctype html><html><head><meta name=viewport content="width=device-width,initial-scale=1"><title>Gesture coach</title>
<style>
*{box-sizing:border-box}body{background:#000;color:#fff;font:16px system-ui;margin:0;padding:16px;display:flex;gap:20px;flex-wrap:wrap}
#view{background:#0b0b0b;border:1px solid #222;max-height:92vh;max-width:100%}
#side{flex:1;min-width:300px;display:flex;flex-direction:column;gap:14px}
#cue{font-size:56px;font-weight:300;line-height:1.1;min-height:64px}#hint{color:#9a9a9a;min-height:22px}
#res{font-size:28px;min-height:36px}.ok{color:#7fd17f}.bad{color:#e08080}.mid{color:#c9b37e}
#bar{height:6px;background:#222}#barf{height:6px;background:#c9b37e;width:0}
button{font-size:18px;padding:10px 18px;background:#1a1a1a;color:#fff;border:1px solid #444;border-radius:6px;cursor:pointer}
#feed div{padding:4px 0;border-bottom:1px solid #1a1a1a;font-variant-numeric:tabular-nums}
#stats{color:#9a9a9a;font-size:14px}#tally{font-size:15px;color:#ccc}.key{color:#666;font-size:13px}
</style></head><body>
<canvas id=view width=480 height=640></canvas>
<div id=side>
 <div id=stats>connecting…</div>
 <div><div id=cue>Live view</div><div id=hint>This is what the mirror sees: you as a stick figure, motion in gold. Swipe to see the engine's verdicts.</div></div>
 <div id=bar><div id=barf></div></div>
 <div id=res></div>
 <div style="display:flex;gap:8px;flex-wrap:wrap"><button id=rec>Record (R)</button><button id=pause>Pause (Space)</button>
  <button id=undo>Throw away last (⌫)</button><button id=flip>Mirror view: on</button></div>
 <div id=tally></div>
 <div><div class=key>Engine decisions, newest first</div><div id=feed></div></div>
</div>
<script>
const $=id=>document.getElementById(id);const cv=$('view'),g=cv.getContext('2d');let mirror=true,last=null,beeped=-1,ac=null;
const E=[[0,1],[0,2],[1,3],[2,4],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
const HE=[[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],[9,13],[13,14],[14,15],[15,16],[13,17],[17,18],[18,19],[19,20],[0,17]];
function beep(f){try{ac=ac||new AudioContext();const o=ac.createOscillator(),q=ac.createGain();o.frequency.value=f||880;q.gain.value=0.15;o.connect(q);q.connect(ac.destination);o.start();o.stop(ac.currentTime+0.1)}catch(x){}}
function post(p){fetch(p,{method:'POST'})}
$('rec').addEventListener('click',()=>{beep(660);post('/start')});$('pause').addEventListener('click',()=>post('/pause'));
$('undo').addEventListener('click',()=>post('/undo'));$('flip').addEventListener('click',()=>{mirror=!mirror;$('flip').textContent='Mirror view: '+(mirror?'on':'off')});
document.addEventListener('keydown',e=>{if(e.key==='r'||e.key==='R'){beep(660);post('/start')}else if(e.key===' '){e.preventDefault();post('/pause')}else if(e.key==='Backspace'){post('/undo')}});
function up(x,y,rot){ // camera grid square (x of 32, y of 24) -> upright cell [col,row] and upright grid size
 const W=32,H=24;if(rot===270)return[y,W-1-x,H,W];if(rot===90)return[H-1-y,x,H,W];if(rot===180)return[W-1-x,H-1-y,W,H];return[x,y,W,H]}
function draw(s){const Wc=cv.width,Hc=cv.height;g.fillStyle='#0b0b0b';g.fillRect(0,0,Wc,Hc);
 const X=u=>mirror?Wc-u*Wc:u*Wc,Y=v=>v*Hc;
 if(s.mask){const bits=[];for(const ch of s.mask){const n=parseInt(ch,16);bits.push(n>>3&1,n>>2&1,n>>1&1,n&1)}
  g.fillStyle='rgba(201,179,126,0.55)';for(let i=0;i<768;i++){if(!bits[i])continue;const[c,r,UW,UH]=up(i%32,Math.floor(i/32),s.rot);
   const u0=c/UW,u1=(c+1)/UW;g.fillRect(Math.min(X(u0),X(u1)),Y(r/UH),Wc/UW,Hc/UH)}}
 g.strokeStyle='#1d1d1d';g.lineWidth=1;for(let i=1;i<4;i++){g.beginPath();g.moveTo(0,Hc*i/4);g.lineTo(Wc,Hc*i/4);g.stroke()}
 const p=s.pose;if(p){const pt=k=>[X(p[2+k*3]/1000),Y(p[3+k*3]/1000),p[4+k*3]];const age=s.pose_age;
  g.globalAlpha=age>1500?0.35:1;g.lineWidth=4;for(const[a,b]of E){const A=pt(a),B=pt(b);if(A[2]<15||B[2]<15)continue;
   g.strokeStyle=(A[2]>=30&&B[2]>=30)?'#ffffff':'#666';g.beginPath();g.moveTo(A[0],A[1]);g.lineTo(B[0],B[1]);g.stroke()}
  for(let k=0;k<17;k++){const A=pt(k);if(A[2]<15)continue;g.fillStyle=k===9||k===10?'#7fd17f':(A[2]>=30?'#fff':'#666');g.beginPath();g.arc(A[0],A[1],k===9||k===10?8:5,0,7);g.fill()}
  g.globalAlpha=1}
 const h=s.hand;if(h&&h[3]>=50){const hp=k=>[X(h[6+k*2]/1000),Y(h[7+k*2]/1000)];g.strokeStyle='#6fb6ff';g.lineWidth=2;
  for(const[a,b]of HE){const A=hp(a),B=hp(b);g.beginPath();g.moveTo(A[0],A[1]);g.lineTo(B[0],B[1]);g.stroke()}}
 g.fillStyle='#9a9a9a';g.font='13px system-ui';g.fillText(mirror?'mirror view':'camera view',10,Hc-10)}
async function tick(){try{const s=await (await fetch('/state')).json();last=s;draw(s);
 $('stats').textContent=(s.err?('mirror not answering: '+s.err+'  ·  '):'')+'brightness '+s.brightness+'/255  ·  camera '+s.looks_s+' looks/s  ·  body '+s.pose_s+' looks/s'+(s.pose_age>1500?'  ·  no body seen':'');
 const c=s.cue;if(s.rec&&c){$('cue').textContent=(s.phase==='go'?'GO: ':'')+c.title;$('cue').style.color=s.phase==='go'?'#7fd17f':'#fff';
  $('hint').textContent=s.paused?'paused: press Space to go on':(c.hint+(s.left!=null?'  ('+Math.ceil(s.left)+' s)':''));$('barf').style.width=(100*s.idx/s.of)+'%';
  if(s.phase==='go'&&beeped!==s.idx){beep(880);beeped=s.idx}
  const R={right:['Engine: right direction ✓','ok'],wrong_dir:['Engine: WRONG direction','bad'],missed:['Engine: missed it','bad'],ok:['Engine: no swipe ✓','ok'],false_swipe:['Engine: false swipe'+(s.false_n>1?' x'+s.false_n:''),'bad']}[s.result]||['',''];
  $('res').textContent=R[0];$('res').className=R[1]}
 else{$('cue').textContent=s.phase==='done'?'Done':'Live view';$('cue').style.color='#fff';$('hint').textContent=s.saved?('Saved: '+s.saved):'Swipe to see the engine\'s verdicts. Press Record for a session (about 2 minutes).';$('res').textContent=''}
 const t=s.tally;$('tally').textContent=t?('So far: swipes right '+t.right+', wrong way '+t.wrong_dir+', missed '+t.missed+'  ·  non-swipe cues: ok '+t.ok+', false swipes '+t.false_swipe):'';
 const f=$('feed');f.textContent='';for(const v of s.verdicts.slice().reverse()){const d=document.createElement('div');const sw=v.result==='swipe';
  d.className=sw?'ok':'mid';d.textContent=(sw?('SWIPE '+(v.dir||'').toUpperCase()):'not a swipe')+'   sure '+(v.p_swipe??'?')+'%   left/right '+(v.p_left??'?')+'/'+(100-(v.p_left??0))+'%   '+(v.looks??'')+' looks, '+(v.ms??'')+' ms   '+v.ago+' s ago';f.appendChild(d)}
}catch(x){$('stats').textContent='coach not answering'}setTimeout(tick,100)}tick();
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype):
        b = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path == "/":
            return self.send(200, PAGE, "text/html; charset=utf-8")
        if self.path == "/state":
            w = now_ms()
            with S.lock:
                cue = None
                if S.rec and 0 <= S.idx < len(S.cues):
                    n = S.cues[S.idx]["cue"]
                    cue = {"name": n, "title": CUES[n][0], "hint": CUES[n][1]}
                tally = None
                if S.cues:
                    tally = {k: sum(1 for c in S.cues if c.get("outcome") == k and not c.get("dropped"))
                             for k in ("right", "wrong_dir", "missed", "ok", "false_swipe")}
                body = {"rot": S.rot, "mask": S.mask, "pose": S.pose, "pose_age": w - S.pose_wall if S.pose_wall else 99999,
                        "hand": S.hand, "brightness": S.brightness, "err": S.err,
                        "looks_s": round(sum(1 for r in S.rates if r[1] == "look") / 3, 1),
                        "pose_s": round(sum(1 for r in S.rates if r[1] == "pose") / 3, 1),
                        "verdicts": [{k: v.get(k) for k in ("result", "dir", "p_swipe", "p_left", "looks", "ms")} |
                                     {"ago": round((w - v.get("wall_ms", w)) / 1000, 1)} for v in S.verdicts],
                        "rec": S.rec, "paused": S.paused, "phase": S.phase, "cue": cue, "idx": max(0, S.idx), "of": len(S.cues),
                        "result": S.result, "tally": tally, "false_n": (S.cues[S.idx].get("false_swipes", 0) if S.rec and 0 <= S.idx < len(S.cues) else 0), "saved": S.saved,
                        "left": (MOVE_S - (time.time() - S.phase_at)) if cue and cue["name"] == "move" and S.phase == "go" else None}
            return self.send(200, json.dumps(body), "application/json")
        self.send(404, "not found", "text/plain")

    def do_POST(self):
        with S.lock:
            if self.path == "/start" and not S.rec:
                pass
            elif self.path == "/pause" and S.rec:
                S.paused = not S.paused
                if not S.paused and S.phase in ("go", "ready"):
                    S.phase, S.phase_at = "ready", time.time()      # start the cue again after a pause
            elif self.path == "/undo" and S.rec and S.idx > 0:
                S.cues[S.idx - 1]["dropped"] = True
        if self.path == "/start" and not S.rec:
            start(NAME if not S.saved else NAME + time.strftime("-%H%M%S"))
        self.send(200, "{}", "application/json")


if __name__ == "__main__":
    NAME = sys.argv[1] if len(sys.argv) > 1 else time.strftime("coach-%Y%m%d-%H%M%S")
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    atexit.register(research_off)
    threading.Thread(target=poll, daemon=True).start()
    print(f"Gesture coach v2 on port {port}; recording name '{NAME}'", flush=True)
    try:
        ThreadingHTTPServer(("0.0.0.0", port), H).serve_forever()
    except KeyboardInterrupt:
        pass
