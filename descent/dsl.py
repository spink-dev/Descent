"""Tiny authoring language for quests. Every step gets a stable id: world.quest.n"""
import textwrap

WORLDS, STEPS, QUESTS = [], {}, {}
d = lambda s: textwrap.dedent(s).strip("\n")


def card(title, body, code=None, widget=None, formula=None):
    return dict(kind="card", title=title, body=d(body), code=d(code) if code else None, widget=widget, formula=formula, xp=0)


def choice(q, options, answer, why, code=None):
    return dict(kind="choice", q=d(q), options=options, answer=answer, why=d(why), code=d(code) if code else None, xp=10)


def number(q, answer, why, tol=0.02, unit="", code=None):
    """tol is relative (or absolute when the answer is 0)."""
    return dict(kind="number", q=d(q), answer=answer, tol=tol, unit=unit, why=d(why), code=d(code) if code else None, xp=15)


def lab(title, brief, predict, options, answer, why, code, timeout=90):
    """Commit to a prediction, then run the experiment, then see whether you were right."""
    return dict(kind="lab", title=title, brief=d(brief), q=predict, options=options, answer=answer, why=d(why),
                starter=d(code), timeout=timeout, xp=20)


def code(title, brief, starter, tests, solution, hints, forbid=(), timeout=60, debug=False, xp=60):
    return dict(kind="code", title=title, brief=d(brief), starter=d(starter), tests=d(tests), solution=d(solution),
                hints=[d(h) for h in hints], forbid=list(forbid), timeout=timeout, debug=debug, xp=xp)


def quest(slug, title, minutes, steps, boss=False):
    return dict(slug=slug, title=title, minutes=minutes, steps=steps, boss=boss)


def world(slug, title, tagline, skill, quests):
    w = dict(slug=slug, title=title, tagline=tagline, skill=skill, quests=quests)
    WORLDS.append(w)
    for q in quests:
        q["id"], q["world"] = f"{slug}.{q['slug']}", slug
        QUESTS[q["id"]] = q
        for i, s in enumerate(q["steps"]):
            s["id"], s["quest"], s["world"] = f"{q['id']}.{i}", q["id"], slug
            if q["boss"] and s["kind"] == "code": s["xp"] = 150
            STEPS[s["id"]] = s
    return w
