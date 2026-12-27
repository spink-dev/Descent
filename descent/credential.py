"""The credential. It is self-issued, so its value is not a signature but that anybody can re-run it.

    python -m descent.credential path/to/credential.json
"""
import hashlib, html, json, os, sys, time
from .content import exam

canon = lambda c: json.dumps({k: v for k, v in c.items() if k != "sha256"}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
digest = lambda c: hashlib.sha256(canon(c).encode()).hexdigest()


def build(name, ex):
    qs = exam.theory(ex["seed"])
    dom = {}
    for q, a in zip(qs, ex["theory"]["answers"]):
        t = dom.setdefault(q["domain"], [0, 0]); t[1] += 1; t[0] += exam.is_right(q, a)
    c = {"type": "Descent AI Research Foundations", "version": 1, "name": name, "issued": time.strftime("%Y-%m-%d"),
         "statement": "Self-issued by the Descent app on the holder's computer. Not accredited. Every result can be reproduced from this file.",
         "seed": ex["seed"], "theory": {"score": ex["theory"]["score"], "by_domain": dom, "answers": ex["theory"]["answers"]},
         "practical": {t: {"passed": r["passed"], "seed": r.get("seed"), "code": r.get("code")} for t, r in ex["practical"]["tasks"].items()},
         "capstone": {k: ex["capstone"][k] for k in ("seed", "code", "result")}}
    c["sha256"] = digest(c)
    return c


def badge_svg(c):
    # the emblem is the learner's own evidence: one ray per domain, its length is the theory score
    import math
    rays = ""
    ds = list(c["theory"]["by_domain"].values())
    for i, (r, n) in enumerate(ds):
        a, l = 2 * math.pi * i / len(ds) - math.pi / 2, 46 + 40 * r / n
        rays += f'<line x1="{120 + 34 * math.cos(a):.1f}" y1="{120 + 34 * math.sin(a):.1f}" x2="{120 + l * math.cos(a):.1f}" y2="{120 + l * math.sin(a):.1f}" stroke="#f1c232" stroke-width="9" stroke-linecap="round"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 240 240" role="img" aria-label="Descent badge"><circle cx="120" cy="120" r="116" fill="#2a1430"/>'
            f'{rays}<circle cx="120" cy="120" r="22" fill="#fff"/><path d="M109 113 q11 24 22 0" fill="none" stroke="#2a1430" stroke-width="4" stroke-linecap="round"/><circle cx="120" cy="117" r="3.6" fill="#2a1430"/></svg>')


def page(c):
    e, r = html.escape, c["capstone"]["result"]
    tasks = "".join(f"<details><summary>{e(exam.ALL[t]['title'])} <span>{'passed' if p['passed'] else 'not passed'}</span></summary><pre>{e(p['code'] or 'not solved')}</pre></details>" for t, p in c["practical"].items())
    rep = "".join(f"<dt>{k.capitalize()}</dt><dd>{e(v)}</dd>" for k, v in r["report"].items())
    dom = "".join(f"<li><b>{ {'zoo': 'Beyond GPT', 'workshop': 'PyTorch workshop'}.get(d) or d.capitalize() }</b> {v[0]} of {v[1]}</li>" for d, v in c["theory"]["by_domain"].items())
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(c['name'])}: {e(c['type'])}</title>
<style>body{{font:17px/1.6 system-ui,sans-serif;color:#2a1430;background:#fff;max-width:760px;margin:0 auto;padding:48px 24px}}header{{display:flex;gap:32px;align-items:center;flex-wrap:wrap}}svg{{width:180px}}h1{{font-size:2.2rem;line-height:1.15;margin:0;letter-spacing:-.02em}}h2{{margin:40px 0 8px;font-size:1.25rem}}p.s{{color:#5d4a63}}ul{{columns:2;padding:0;list-style:none}}summary{{cursor:pointer;padding:10px 0;font-weight:600}}summary span{{font-weight:400;color:#5d4a63}}pre{{background:#f6f3f7;padding:16px;border-radius:8px;overflow:auto;font-size:13px;line-height:1.5}}dt{{font-weight:600}}dd{{margin:0 0 12px}}code{{word-break:break-all}}</style>
<header>{badge_svg(c)}<div><h1>{e(c['name'])}</h1><p>{e(c['type'])}<br>{c['issued']}</p></div></header>
<h2>Research project</h2><p>Three fresh seeds on a hidden split: baseline {sum(r['baseline'])/3:.3f}, proposed {sum(r['proposed'])/3:.3f}. Gain {r['gain']:.3f} ± {r['se']:.3f} nats. Claimed beforehand: {r['claim']:.3f}.</p><dl>{rep}</dl><details><summary>Code</summary><pre>{e(c['capstone']['code'])}</pre></details>
<h2>Practical exam</h2><p>{sum(p['passed'] for p in c['practical'].values())} of {len(c['practical'])} tasks solved against hidden tests, without hints.</p>{tasks}
<h2>Theory</h2><p>{c['theory']['score']:.0%} of {len(c['theory']['answers'])} questions.</p><ul>{dom}</ul>
<h2>Verify it yourself</h2><p class="s">{e(c['statement'])} With the Descent app: <code>python -m descent.credential credential.json</code> recomputes the theory score and reruns all the code.</p><p class="s"><code>sha256 {c['sha256']}</code></p></html>"""


def write(c, base):
    d = os.path.join(base, "credentials", c["sha256"][:12]); os.makedirs(d, exist_ok=True)
    for fn, txt in {"credential.json": json.dumps(c, ensure_ascii=False, indent=1), "badge.svg": badge_svg(c), "certificate.html": page(c)}.items():
        with open(os.path.join(d, fn), "w", encoding="utf-8") as f: f.write(txt)
    return d


def verify(path):
    from .runner import Runner
    with open(path, encoding="utf-8") as f: c = json.load(f)
    ok = digest(c) == c["sha256"]; print("checksum      ", "ok" if ok else "CHANGED")
    qs, ans = exam.theory(c["seed"]), c["theory"]["answers"]
    s = sum(exam.is_right(q, a) for q, a in zip(qs, ans)) / len(qs); t = len(ans) == len(qs) and abs(s - c["theory"]["score"]) < 1e-9 and s >= .75; ok &= t
    print(f"theory         {'ok' if t else 'WRONG'}  {s:.0%}")
    drawn = exam.draw(c["seed"]); same = list(c["practical"]) == drawn; ok &= same
    R, passed = Runner(), 0
    try:
        for tid in drawn:
            p = c["practical"].get(tid, {})
            if not p.get("passed"): print(f"{tid:14s} not solved"); continue
            x = exam.ALL[tid]; j = R.run_sync(dict(code=p["code"], tests=x["tests"], forbid=x["forbid"], seed=p["seed"]), x["timeout"]); passed += j.ok
            print(f"{tid:14s} {'ok' if j.ok else 'FAILS'}")
        x = exam.CAPSTONE; print("capstone       running, takes a few minutes…", flush=True)
        j = R.run_sync(dict(code=c["capstone"]["code"], tests=x["tests"], forbid=x["forbid"], seed=c["capstone"]["seed"]), x["timeout"])
        print(f"capstone       {'ok' if j.ok else 'FAILS'}  gain {j.result.get('gain', 0):.3f} (certified {c['capstone']['result']['gain']:.3f})")
        ok &= passed >= 3 and j.ok
    finally: R.close()
    print("\nVERIFIED" if ok else "\nNOT VERIFIED"); return ok


if __name__ == "__main__":
    sys.exit(not verify(sys.argv[1]))
