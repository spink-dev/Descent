"""Every reference solution must pass (stretch included), every starter must fail, every lab must run.
usage: python build/verify_content.py [filter] [--labs]"""
import json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from descent import dsl, content

def run(payload, timeout):
    try:
        r = subprocess.run([sys.executable, "-W", "ignore", "-m", "descent.worker"], input=json.dumps(payload) + "\n", capture_output=True, text=True,
                           encoding="utf-8", cwd=ROOT, timeout=timeout + 40)
    except subprocess.TimeoutExpired: return [], None, 999
    ev = [json.loads(l) for l in r.stdout.splitlines() if l.startswith("{")]
    done = [e for e in ev if e["t"] == "done"]
    if not done: ev.append({'t':'error','s':f'worker died, exit {r.returncode}: '+(r.stderr or '')[-600:]})
    return ev, done[-1] if done else None, done[-1]["secs"] if done else -1

def check(s):
    out = []
    if s["kind"] == "lab":
        ev, d, secs = run({"code": s["starter"]}, s["timeout"])
        txt = "".join(e.get("s", "") for e in ev if e["t"] in ("out", "error"))
        return bool(d and d["ok"]), f"LAB {s['id']} {secs}s  expected answer: {s['options'][s['answer']]!r}\n" + txt
    good = True
    for sd in SEEDS:
        ev, d, secs = run({"code": s["solution"], "tests": s["tests"], "forbid": s["forbid"], "seed": sd}, s["timeout"])
        bad = [e for e in ev if (e["t"] == "test" and not e["ok"]) or e["t"] == "error"]
        ok = bool(d and d["ok"] and not bad and secs < s["timeout"]); good &= ok
        notes = " | ".join(f"{e['msg']}" for e in ev if e["t"] == "test" and e["ok"] and e["msg"])
        out.append(f"{'ok ' if ok else 'BAD'} {s['id']} seed{sd} {secs}s {notes}" + "".join(f"\n     x {e.get('label','')}: {e.get('msg', e.get('s'))}" for e in bad))
    ev, d, _ = run({"code": s["starter"], "tests": s["tests"], "forbid": s["forbid"]}, s["timeout"])
    if d and d["ok"]: good = False; out.append(f"BAD {s['id']}: the starter already passes")
    return good, "\n".join(out)

args = [a for a in sys.argv[1:] if not a.startswith("--")]
SEEDS = (0, 7) if "--quick" not in sys.argv else (0,)
from descent.content import exam
steps = [s for s in [*dsl.STEPS.values(), *exam.ALL.values()] if s["kind"] in ("code", "lab") and (not args or any(a in s["id"] for a in args))]
if "--fails" in sys.argv: pass
t = time.time()
with ThreadPoolExecutor(3) as ex: res = list(ex.map(check, steps))
for ok, txt in res: print(txt)
print(f"\n{sum(o for o, _ in res)}/{len(res)} fine in {time.time()-t:.0f}s")
sys.exit(not all(o for o, _ in res))
