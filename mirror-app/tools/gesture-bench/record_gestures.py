r"""Record the mirror's swipe black box (numbers only) while Ben swipes. Read-only on the mirror.

Usage: python tools\record_gestures.py <name> [minutes]
Writes mirror-panes\recordings\<name>.json with {looks: {columns, rows}, strokes, gesture} for the bench.
The control key is read from HA's .storage over Samba and never printed.
"""
import json, os, sys, time, urllib.request

MIRROR = "http://192.168.1.181:8099"
STORE = r"\\HOMEASSISTANT\config\.storage\glass_panes.displays"
HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, "..", "mirror-panes", "recordings")


def find_key(o):
    if isinstance(o, dict):
        blob = json.dumps(o)
        if "192.168.1.181" in blob and isinstance(o.get("key"), str) and o["key"]:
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


def get(path, key):
    r = urllib.request.Request(MIRROR + path, headers={"X-Glass-Panes-Key": key})
    with urllib.request.urlopen(r, timeout=10) as resp:
        return json.loads(resp.read().decode())


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else time.strftime("rec-%Y%m%d-%H%M%S")
    minutes = float(sys.argv[2]) if len(sys.argv) > 2 else 3
    key = find_key(json.load(open(STORE, encoding="utf-8")).get("data"))
    if not key:
        sys.exit("mirror key not found in " + STORE)
    os.makedirs(OUTDIR, exist_ok=True)
    first = get("/gesture/looks?from=0", key)
    nxt = first.get("total", first.get("next", 0))
    columns = first.get("columns")
    rows = []
    t_end = time.time() + minutes * 60
    print(f"Recording '{name}' for {minutes} min. Start swiping now.", flush=True)
    while time.time() < t_end:
        time.sleep(4)
        page = get(f"/gesture/looks?from={nxt}", key)
        got = page.get("rows", [])
        rows.extend(got)
        nxt = page.get("next", nxt)
        columns = columns or page.get("columns")
        print(f"  {len(rows)} looks", flush=True)
    out = {"name": name, "columns": columns, "rows": rows,
           "strokes": get("/gesture/strokes", key), "gesture": get("/gesture", key)}
    path = os.path.join(OUTDIR, name + ".json")
    json.dump(out, open(path, "w", encoding="utf-8"))
    print("WROTE", path, len(rows), "looks")


if __name__ == "__main__":
    main()
