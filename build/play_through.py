"""Plays the whole game over HTTP with the reference solutions, then the exam, against a TEST server.
usage: python build/play_through.py http://localhost:4748 [--only-exam]"""
import json, os, re, sys, time, urllib.request, urllib.error
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from descent import content
from descent.content import exam
from descent.dsl import STEPS, WORLDS
B = sys.argv[1]; assert ":4747" not in B, "never run this against your real progress"
TOK = re.search(r'name="token" content="([^"]+)"', urllib.request.urlopen(B).read().decode())[1]
def api(p, b=None, tok=TOK, host=None):
    r = urllib.request.Request(f"{B}/api/{p}", json.dumps(b).encode() if b is not None else None, {"X-Descent-Token": tok, **({"Host": host} if host else {})})
    try: return json.load(urllib.request.urlopen(r))
    except urllib.error.HTTPError as e: return {"HTTP": e.code, **json.load(e)}
def run(b):
    r = api("run", b); assert "job" in r, r
    n, ev = 0, []
    while True:
        x = api(f"job?id={r['job']}&since={n}"); n += len(x["events"]); ev += x["events"]
        if x["finished"]: return ev[-1], ev
assert api("overview", tok="x")["HTTP"] == 403 and api("overview", host="evil.example")["HTTP"] == 403; print("token and host checks ok")
if "--only-exam" not in sys.argv:
    assert "HTTP" in api("exam", {"action": "new"}), "exam must be locked"
    order = [s for w in WORLDS for q in w["quests"] for s in q["steps"]]
    for s in order:
        k = s["kind"]
        if k == "card": api("done", {"step": s["id"]})
        elif k in ("choice", "number"): r = api("answer", {"step": s["id"], "value": s["answer"]}); assert r["ok"], s["id"]
        elif k == "lab":
            assert "HTTP" in api("run", {"mode": "lab", "step": s["id"], "code": s["starter"]}) or api("overview"), "lab without a prediction"
            api("answer", {"step": s["id"], "value": s["answer"]}); d, _ = run({"mode": "lab", "step": s["id"], "code": s["starter"]}); assert d["outcome"]["passed"] and d["outcome"]["right"], (s["id"], d)
        else:
            assert "HTTP" in api(f"solution?step={s['id']}"), "solution leaked before solving"
            d, ev = run({"mode": "submit", "step": s["id"], "code": s["solution"]})
            if not d["outcome"]["passed"]: print("NOT PASSED", s["id"], [e for e in ev if e["t"] in ("test", "error")])
            else: print(f"{s['id']:28s} +{d['outcome']['xp']} XP  bonus {d['outcome']['stretch'] if d['outcome']['hasStretch'] else '-'}", flush=True)
    o = api("overview"); print(f"\nXP {o['xp']}/{o['total']}  loss {o['loss']}  rank {o['rank']['name']}  exam open: {o['examOpen']}\n")
e = api("exam", {"action": "new"}); assert e.get("stage") == "open", e
e = api("exam", {"action": "theory"}); assert not any("answer" in q or "why" in q for q in e["theory"]["questions"]), "answers leaked"
# find the seed by matching the paper: the test server's data directory
seed = json.load(open(os.path.join(os.environ["DESCENT_DATA"], "progress.json"), encoding="utf-8"))["exam"]["seed"]
for i, q in enumerate(exam.theory(seed)): api("exam", {"action": "answer", "i": i, "value": q["answer"] if i else "wrong"})
e = api("exam", {"action": "finish"}); print("theory", e["theory"]["status"], round(e["theory"]["score"], 3))
e = api("exam", {"action": "practical"})
for t in e["practical"]["tasks"]:
    assert "solution" not in t; d, ev = run({"mode": "submit", "step": t["id"], "code": exam.ALL[t["id"]]["solution"]}); print(t["id"], d["outcome"], [x["msg"] for x in ev if x["t"] == "test" and not x["ok"]])
if api("exam")["practical"]["status"] == "running": api("exam", {"action": "hand_in"})
d, ev = run({"mode": "submit", "step": "exam.capstone", "code": exam.CAPSTONE["solution"]}); print("capstone", d["outcome"], [x["msg"] for x in ev if x["t"] == "test"])
e = api("exam", {"action": "issue", "name": "Test Person"}); print("credential", e.get("credential") or e)
