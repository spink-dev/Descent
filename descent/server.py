"""Local web server. Standard library only. Listens on 127.0.0.1 and only talks to its own page:
this server executes code, so every API call needs the per-launch token that is embedded in index.html."""
import ast, json, mimetypes, os, re, secrets, sys, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse
from . import credential
from .content import exam
from .dsl import QUESTS, STEPS, WORLDS
from .labkit import __file__ as LABKIT
from .runner import Runner
from .state import DATA, HINT_COST, ROOT, TOTAL_XP, Store

WEB, TOKEN = os.path.join(ROOT, "web"), secrets.token_urlsafe(24)
S, R = Store(), None
THEORY_MIN, PRACTICAL_MIN = 40, 150


class Bad(Exception):
    pass


def checks(tests):
    """The learner sees what will be checked, never how."""
    return [{"label": ast.get_docstring(n) or n.name, "stretch": n.name.startswith("test_stretch")}
            for n in ast.parse(tests).body if isinstance(n, ast.FunctionDef) and n.name.startswith("test_")]


def public(s, reveal=None):
    o = {k: s[k] for k in ("id", "kind", "title", "body", "code", "widget", "formula", "q", "options", "unit", "xp", "brief", "debug", "timeout") if s.get(k) not in (None, "")}
    st = S.d["steps"].get(s["id"], {})
    if s["kind"] == "code":
        o.update(starter=s["starter"], checks=checks(s["tests"]), hints=len(s["hints"]), shown=s["hints"][: st.get("hints", 0)], forbid=s["forbid"])
    if s["kind"] == "lab": o["starter"] = s["starter"]
    o["draft"] = S.d["drafts"].get(s["id"])
    o["state"] = {k: st.get(k) for k in ("done", "xp", "stretch", "attempts", "answer")}
    if reveal or (reveal is None and st.get("done") and s["kind"] in ("choice", "number", "lab")):
        o["solution"] = {"answer": s["answer"], "why": s["why"]}
    return o


def next_step():
    """The single recommendation: first open quest in the first world whose boss still stands."""
    begun = {w["slug"] for w in WORLDS for q in w["quests"] for s in q["steps"] if S.d["steps"].get(s["id"], {}).get("done")}
    for w in WORLDS:
        if S.boss_beaten(w["slug"]): continue
        if w.get("optional") and begun and w["slug"] not in begun: continue      # skipped the pre-course
        for q in w["quests"]:
            if not S.quest_done(q["id"]):
                i = next(i for i, s in enumerate(q["steps"]) if not S.d["steps"].get(s["id"], {}).get("done"))
                return {"quest": q["id"], "title": q["title"], "world": w["title"], "minutes": q["minutes"], "step": i, "of": len(q["steps"]), "boss": q["boss"]}
    return None


def overview():
    ds = S.d["steps"]
    worlds = [{**{k: w[k] for k in ("slug", "title", "tagline", "skill")}, "cleared": S.boss_beaten(w["slug"]), "optional": bool(w.get("optional")),
               "quests": [{"id": q["id"], "title": q["title"], "minutes": q["minutes"], "boss": q["boss"], "steps": len(q["steps"]),
                           "done": sum(bool(ds.get(s["id"], {}).get("done")) for s in q["steps"]),
                           "stretch": any(ds.get(s["id"], {}).get("stretch") for s in q["steps"]),
                           "kinds": [s["kind"] for s in q["steps"]]} for q in w["quests"]]} for w in WORLDS]
    return {"worlds": worlds, "xp": S.xp(), "total": TOTAL_XP, "loss": S.loss(), "rank": S.rank(), "next": next_step(), "due": len(S.due()),
            "days": S.d["days"][-120:], "log": S.d["log"], "thoughts": S.d["thoughts"], "surprises": S.d["surprises"], "predictions": S.d["predictions"],
            "examOpen": S.exam_open(), "exam": exam_view(), "device": R.info, "clean": sum(1 for i, s in ds.items() if i in STEPS and STEPS[i]["kind"] == "code" and s.get("done") and not s.get("hints"))}


# ------------------------------------------------------------------ exam
def ex(): return S.d["exam"]


def exam_view():
    e = ex()
    if not e: return {"stage": "none"}
    now, th, pr, cp = time.time(), e.get("theory", {}), e.get("practical", {}), e.get("capstone", {})
    expire()
    v = {"stage": "open", "attempt": e["attempt"], "theory": {k: th.get(k) for k in ("status", "score", "deadline", "by_domain")},
         "practical": {"status": pr.get("status"), "deadline": pr.get("deadline"), "tasks": []},
         "capstone": {"status": cp.get("status"), "result": cp.get("result")}, "credential": e.get("credential"), "now": now,
         "minutes": [THEORY_MIN, PRACTICAL_MIN]}
    if th.get("status") == "running":
        v["theory"]["questions"] = [{k: q[k] for k in ("kind", "q", "options", "unit", "domain") if k in q} for q in exam.theory(e["seed"])]
        v["theory"]["answers"] = th["answers"]
    if pr.get("status") in ("running", "passed", "failed"):
        v["practical"]["tasks"] = [{**public({**exam.ALL[t], "xp": 0}, False), "passed": x["passed"], "slot": exam.SLOTS[t.split(".")[1]]} for t, x in pr["tasks"].items()]
    if pr.get("status") == "passed": v["capstone"]["task"] = public({**exam.CAPSTONE, "xp": 0}, False)
    return v


def expire():
    e, now = ex(), time.time()
    if e.get("theory", {}).get("status") == "running" and now > e["theory"]["deadline"] + 5: grade_theory()
    p = e.get("practical", {})
    if p.get("status") == "running" and now > p["deadline"] + 5: p["status"] = "failed"; S.save()


def new_exam():
    S.d["exam"] = {"seed": secrets.randbelow(10 ** 9), "attempt": ex().get("attempt", 0) + 1,
                   "theory": {"status": "ready"}, "practical": {"status": "locked"}, "capstone": {"status": "locked"}}
    for t in exam.ALL: S.d["drafts"].pop(t, None)
    S.save()


def grade_theory():
    e = ex(); t, qs = e["theory"], exam.theory(e["seed"])
    ok = [exam.is_right(q, a) for q, a in zip(qs, t["answers"])]
    dom = {}
    for q, o in zip(qs, ok): x = dom.setdefault(q["domain"], [0, 0]); x[0] += o; x[1] += 1
    t.update(score=sum(ok) / len(qs), by_domain=dom)
    t["status"] = "passed" if t["score"] >= .75 else "failed"
    if t["status"] == "passed": e["practical"]["status"] = "ready"
    S.save()


# ------------------------------------------------------------------ API
def api_answer(b):
    s = STEPS.get(b["step"])
    if not s or s["kind"] not in ("choice", "number", "lab"): raise Bad("Unknown question")
    v = b.get("value")
    ok = exam.is_right({**s, "kind": "number" if s["kind"] == "number" else "choice"}, v)
    if s["kind"] == "number":
        try: float(str(v).replace(",", "."))
        except ValueError: raise Bad("Please enter a number.")
    st = S.step(s["id"])
    if s["kind"] == "lab":                               # a prediction: stored, resolved after the run
        if not st["done"]: st["answer"] = int(v); S.save()
        return {"committed": True}
    if not b.get("review") and st["done"]: gain = 0
    else:
        S.remember(s["id"], ok)
        st["answer"] = v
        gain = 0 if b.get("review") else S.award(s["id"], s["xp"] if ok else 3)
        S.save()
    return {"ok": ok, "answer": s["answer"], "why": s["why"], "xp": gain}


def finish_lab(s):
    def done(job):
        if not job.ok: return {"passed": False}
        st = S.step(s["id"]); right = st.get("answer") == s["answer"]
        if not st["done"]: S.d["predictions"] += 1; S.d["surprises"] += not right; S.remember(s["id"], right)
        return {"passed": True, "right": right, "answer": s["answer"], "why": s["why"], "xp": S.award(s["id"], s["xp"])}
    return done


def finish_code(s):
    def done(job):
        st = S.step(s["id"]); st["attempts"] += 1
        with job.cond: tests = [e for e in job.events if e["t"] == "test"]
        if not job.ok: S.save(); return {"passed": False}
        bonus = [t for t in tests if t["stretch"]]
        st["stretch"] = st["stretch"] or bool(bonus) and all(t["ok"] for t in bonus)
        gain = S.award(s["id"], max(s["xp"] - HINT_COST * st["hints"], s["xp"] // 2) + (20 if st["stretch"] else 0))
        return {"passed": True, "xp": gain, "stretch": st["stretch"], "hasStretch": bool(bonus)}
    return done


def finish_exam(tid, code, sd):
    attempt = ex()["attempt"]
    def done(job):
        e = ex()
        if e.get("attempt") != attempt: return {"passed": False}
        if tid == exam.CAPSTONE["id"]:
            if job.ok: e["capstone"] = {"status": "passed", "seed": sd, "code": code, "result": job.result}; S.save()
            return {"passed": job.ok}
        p = e["practical"]
        if job.ok and p["status"] == "running":
            p["tasks"][tid] = {"passed": True, "seed": sd, "code": code}
            if all(t["passed"] for t in p["tasks"].values()): p["status"] = "passed"; e["capstone"]["status"] = "ready"
            S.save()
        return {"passed": job.ok}
    return done


def api_run(b):
    code, mode, sid = str(b.get("code", ""))[:200_000], b.get("mode"), b.get("step")
    s = STEPS.get(sid) or exam.ALL.get(sid)
    if s: S.d["drafts"][sid] = code; S.save()
    if mode == "submit" and s and s["kind"] == "code":
        if sid in exam.ALL:
            expire(); e = ex(); p = e.get("practical", {})
            if sid == exam.CAPSTONE["id"]:
                if e.get("capstone", {}).get("status") not in ("ready", "passed"): raise Bad("The project is not open yet.")
            elif p.get("status") != "running" or sid not in p["tasks"]: raise Bad("The practical exam is not running.")
            sd = secrets.randbelow(10 ** 6); fin = finish_exam(sid, code, sd)
        else: sd, fin = secrets.randbelow(10 ** 6), finish_code(s)
        j = R.submit(dict(code=code, tests=s["tests"], forbid=s["forbid"], seed=sd), s["timeout"], fin)
    elif mode == "lab" and s and s["kind"] == "lab":
        st = S.step(sid)
        if st.get("answer") is None: raise Bad("Commit to a prediction first.")
        j = R.submit(dict(code=code), max(s["timeout"], 120), finish_lab(s))
    else:
        j = R.submit(dict(code=code), 1800)
    return {"job": j.id}


def api_exam(b):
    a, e = b["action"], ex()
    if a in ("new", "theory", "practical") and not S.exam_open(): raise Bad("Beat all bosses first.")
    if a == "new":
        if e.get("credential"): raise Bad("You already passed.")
        new_exam()
    elif a == "theory" and e["theory"]["status"] == "ready":
        e["theory"].update(status="running", deadline=time.time() + THEORY_MIN * 60, answers=[None] * len(exam.theory(e["seed"])))
    elif a == "answer" and e["theory"]["status"] == "running":
        expire()
        if e["theory"]["status"] == "running": e["theory"]["answers"][int(b["i"])] = b["value"]
    elif a == "finish" and e["theory"]["status"] == "running": grade_theory()
    elif a == "practical" and e["practical"]["status"] == "ready":
        e["practical"].update(status="running", deadline=time.time() + PRACTICAL_MIN * 60, tasks={t: {"passed": False} for t in exam.draw(e["seed"])})
    elif a == "hand_in" and e["practical"]["status"] == "running":
        ok = sum(t["passed"] for t in e["practical"]["tasks"].values()) >= 3
        e["practical"]["status"] = "passed" if ok else "failed"
        if ok: e["capstone"]["status"] = "ready"
    elif a == "issue" and e.get("capstone", {}).get("status") == "passed":
        name = str(b.get("name", "")).strip()[:80]
        if not name: raise Bad("Please enter a name.")
        c = credential.build(name, e); credential.write(c, DATA)
        e["credential"] = {"id": c["sha256"][:12], "name": name, "issued": c["issued"]}
    else: raise Bad("That is not possible right now.")
    S.save()
    return exam_view()


def notebook(sid):
    s = STEPS.get(sid)
    if not s: raise Bad("Unknown task")
    with open(LABKIT, encoding="utf-8") as f: kit = f.read()
    cell = lambda k, t: {"cell_type": k, "metadata": {}, "source": t.splitlines(True), **({"outputs": [], "execution_count": None} if k == "code" else {})}
    return {"nbformat": 4, "nbformat_minor": 5, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"}, "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "cells": [cell("markdown", f"# {s['title']}\n\n{s['brief']}\n\nExperiment freely here. To get credit, submit your code in Descent."), cell("code", "import numpy as np\n" + kit),
                      cell("code", S.d["drafts"].get(sid) or s["starter"]), cell("code", "if _hist: plot()")]}


def api_draft(b):
    if b["step"] in STEPS or b["step"] in exam.ALL or b["step"] == "sandbox":
        S.d["drafts"][b["step"]] = str(b["code"])[:200_000]; S.save()
    return {}


def api_done(b):
    s = STEPS[b["step"]]
    if s["kind"] != "card": raise Bad("Only cards can be ticked off.")
    S.award(s["id"], 0); return {}


def api_hint(b):
    s, st = STEPS[b["step"]], S.step(b["step"])
    if st["hints"] < len(s["hints"]): st["hints"] += 1; S.save()
    return {"shown": s["hints"][: st["hints"]]}


def api_thought(b):
    if b.get("remove") is not None: S.d["thoughts"] = [t for t in S.d["thoughts"] if t["id"] != b["remove"]]
    elif str(b.get("text", "")).strip(): S.d["thoughts"].append({"id": secrets.token_hex(4), "text": str(b["text"]).strip()[:500]})
    S.save(); return {"thoughts": S.d["thoughts"]}


def get_quest(q):
    x = QUESTS.get(q["id"][0])
    if not x: raise Bad("Unknown quest")
    w = next(w for w in WORLDS if w["slug"] == x["world"])
    return {"id": x["id"], "title": x["title"], "boss": x["boss"], "minutes": x["minutes"], "world": {"slug": w["slug"], "title": w["title"]}, "steps": [public(s) for s in x["steps"]],
            "needs": [{"id": n, "title": QUESTS[n]["title"], "done": S.quest_done(n)} for n in x.get("needs", [])]}


def get_solution(q):
    s = STEPS[q["step"][0]]
    if s["kind"] != "code" or not S.d["steps"].get(s["id"], {}).get("done"): raise Bad("Unlocks once you have solved it.")
    return {"code": s["solution"]}


def get_job(q):
    j = R.jobs.get(q["id"][0])
    if not j: raise Bad("Unknown run")
    ev, fin = j.wait_events(int(q["since"][0]))
    return {"events": ev[:600], "finished": fin and len(ev) <= 600}


def get_review(q):
    out = []
    for sid in S.due()[:10]:
        s = STEPS[sid]; o = public(s, False)
        if s["kind"] == "lab": continue
        out.append({**o, "world": next(w["title"] for w in WORLDS if w["slug"] == s["world"])})
    return {"cards": out}


GET = {"overview": lambda q: overview(), "quest": get_quest, "job": get_job, "solution": get_solution, "review": get_review,
       "exam": lambda q: exam_view(), "draft": lambda q: {"code": S.d["drafts"].get(q["step"][0])}, "notebook": lambda q: notebook(q["step"][0])}
POST = {"answer": api_answer, "run": api_run, "stop": lambda b: R.stop(b["job"]) or {}, "hint": api_hint, "done": api_done, "draft": api_draft,
        "thought": api_thought, "exam": api_exam}


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes): body = json.dumps(body, ensure_ascii=False).encode()
        self.send_response(code)
        for k, v in {"Content-Type": ctype + ("; charset=utf-8" if ctype.startswith(("text", "application/j")) else ""), "Content-Length": len(body), "Cache-Control": "no-store",
                     "X-Content-Type-Options": "nosniff", "X-Frame-Options": "SAMEORIGIN", "Referrer-Policy": "no-referrer"}.items(): self.send_header(k, str(v))
        self.end_headers(); self.wfile.write(body)

    def handle_any(self, method):
        u = urlparse(self.path)
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(min(n, 2_000_000)) if n else b""
        if re.sub(r":\d+$", "", self.headers.get("Host", "")) not in ("127.0.0.1", "localhost"): return self.send(403, {"error": "Local access only"})
        try:
            if u.path.startswith("/api/"):
                if not secrets.compare_digest(self.headers.get("X-Descent-Token", ""), TOKEN): return self.send(403, {"error": "The app was restarted. Reload the page."})
                f = (GET if method == "GET" else POST).get(u.path[5:])
                if not f: return self.send(404, {"error": "Not found"})
                if u.path == "/api/job": return self.send(200, f(parse_qs(u.query)))        # long poll, without the lock
                with S.lock: r = f(parse_qs(u.query) if method == "GET" else json.loads(raw or b"{}"))
                return self.send(200, r)
            if method != "GET": return self.send(405, {"error": "Not allowed"})
            base, rel = (os.path.join(DATA, "credentials"), u.path[13:]) if u.path.startswith("/credentials/") else (WEB, u.path.lstrip("/") or "index.html")
            p = os.path.realpath(os.path.join(base, rel))
            if not p.startswith(os.path.realpath(base) + os.sep) or not os.path.isfile(p): return self.send(404, b"Not found", "text/plain")
            with open(p, "rb") as f: data = f.read()
            if rel == "index.html": data = data.replace(b"__TOKEN__", TOKEN.encode())
            self.send(200, data, {".js": "text/javascript", ".css": "text/css"}.get(os.path.splitext(p)[1]) or mimetypes.guess_type(p)[0] or "application/octet-stream")
        except Bad as e: self.send(400, {"error": str(e)})
        except (KeyError, ValueError, IndexError, TypeError) as e: self.send(400, {"error": f"Invalid request ({type(e).__name__})"})
        except (ConnectionError, OSError): pass

    def do_GET(self): self.handle_any("GET")
    def do_POST(self): self.handle_any("POST")


class Srv(ThreadingHTTPServer):
    daemon_threads, allow_reuse_address = True, False


def main():
    global R
    port = int(os.environ.get("PORT") or 4747)
    try: srv = Srv(("127.0.0.1", port), H)
    except OSError:
        print(f"Port {port} is taken. Descent may already be running: http://localhost:{port}"); return
    R = Runner()
    print(f"Descent is running: http://localhost:{port}   (Ctrl+C to stop)", flush=True)
    if "--no-open" not in sys.argv: threading.Timer(.6, webbrowser.open, (f"http://localhost:{port}",)).start()
    try: srv.serve_forever()
    except KeyboardInterrupt: pass
    finally: R.close()


if __name__ == "__main__":
    main()
