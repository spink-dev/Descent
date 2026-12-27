import {$, h, api, toast, guard, md, mdiv, svg, lineChart, heatmap, fmt} from "/ui.js";
import {widgets} from "/widgets.js";
import {createEditor, highlight} from "/vendor/editor.js";

let O = null, cleanup = [], keyHandler = null, view = 0;
const main = $("#main"), go = p => { location.hash = p; };
const mount = (...k) => { main.replaceChildren(...k.flat().filter(Boolean)); };
const clear = () => { cleanup.forEach(f => f()); cleanup = []; keyHandler = null; view++; };
const refresh = async () => { const old = O?.loss; O = await api("overview"); header(old); };
addEventListener("keydown", e => { if (!e.target.closest("input,textarea,.cm-editor,select,dialog")) keyHandler?.(e); });

// ---------------------------------------------------------------- header
function header(old) {
  const at = location.hash.split("/")[1] || "today", link = (p, t, n) => h("a", {href: "#/" + (p === "today" ? "" : p), "aria-current": at === p || (p === "map" && at === "q") ? "page" : null}, t, n ? h("span.pill", {"aria-label": `${n} due`}, n) : null);
  const b = h("b", {}, O.loss.toFixed(2));
  $("#top").replaceChildren(h("a.logo", {href: "#/"}, h("span", {html: '<svg width="26" height="26" viewBox="0 0 32 32" aria-hidden="true"><rect width="32" height="32" rx="8" fill="#2a1430"/><path d="M6 7c4 14 9 17 20 18" fill="none" stroke="#f1c232" stroke-width="3.6" stroke-linecap="round"/></svg>', style: "display:flex"}), "Descent"),
    h("nav", {"aria-label": "Main"}, link("today", "Today"), link("map", "Map"), link("lab", "Sandbox"), link("review", "Review", O.due), link("exam", "Exam")),
    h("a.lossread", {href: "#/", title: "Your loss. It falls when you prove a skill."}, "Your loss", b),
    h("button.icon", {"aria-label": "Switch light or dark theme", onclick: () => { const t = document.documentElement.dataset.theme === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t; localStorage.theme = t; }, html: '<svg width="20" height="20" viewBox="0 0 20 20" aria-hidden="true"><circle cx="10" cy="10" r="7.5" fill="none" stroke="currentColor" stroke-width="2"/><path d="M10 2.5a7.5 7.5 0 0 1 0 15z" fill="currentColor"/></svg>'}));
  if (old && old > O.loss && !matchMedia("(prefers-reduced-motion: reduce)").matches) { const t0 = performance.now(), f = t => { const k = Math.min(1, (t - t0) / 900), e = 1 - (1 - k) ** 4; b.textContent = (old + (O.loss - old) * e).toFixed(2); if (k < 1 && b.isConnected) requestAnimationFrame(f); }; requestAnimationFrame(f); }
}

// ---------------------------------------------------------------- today
function today() {
  const n = O.next, started = O.xp > 0, pts = [[0, 10.825], ...O.log.map((l, i) => [i + 1, l[1]])], end = pts.length - 1, left = Math.max(12, Math.round(end * (1 / Math.max(.02, O.xp / O.total) - 1)) || 40), f0 = O.xp / O.total, goal = Array.from({length: 41}, (_, k) => { const f = f0 + (1 - f0) * k / 40; return [end + Math.min(left, end ? end * 3 + 12 : 40) * k / 40, .8 + 10.025 * Math.exp(-3.2 * f)]; });
  const cta = n ? h("a.btn.go.big", {href: `#/q/${n.quest}/${n.step}`}, n.step ? "Continue" : started ? "Start" : "Start the first quest", h("kbd", {}, "Enter")) : h("a.btn.go.big", {href: "#/exam"}, "Go to the exam");
  const open = O.worlds.filter(w => !w.cleared), boss = open[0]?.quests.at(-1), quick = O.due ? ["#/review", `Review ${O.due} question${O.due > 1 ? "s" : ""}`] : n ? [`#/q/${n.quest}/${n.step}`, "One single step"] : ["#/lab", "Play in the sandbox"];
  const input = h("input", {type: "text", placeholder: "Something popped into your head? Park it.", "aria-label": "Park a thought", maxlength: 500}), list = h("ul");
  const thoughts = l => list.replaceChildren(...l.map(t => h("li", {}, h("span", {}, t.text), h("button.btn.plain", {"aria-label": `Done: ${t.text}`, onclick: guard(async () => { O.thoughts = (await api("thought", {remove: t.id})).thoughts; thoughts(O.thoughts); })}, "Done")))); thoughts(O.thoughts);
  const stats = [`Rank: ${O.rank.name}.`, O.rank.next ? `${O.rank.to_next} XP to ${O.rank.next}.` : "", O.predictions ? `${O.predictions - O.surprises} of ${O.predictions} predictions right.` : ""].filter(Boolean).join(" ");
  mount(h("section.hero.night", {}, h("div.wrap.today", {},
      h("div", {}, h("p.muted", {}, n ? `${n.world}, ${n.boss ? "boss fight" : `about ${n.minutes} min`}${n.step ? `, step ${n.step + 1} of ${n.of}` : ""}` : "All bosses beaten"), h("h1", {}, n ? n.title : "You are ready"), !started && h("p", {}, "You are the model. Your loss starts at 10.82, pure guessing, and falls each time you prove a skill. Reading alone does not move it."), cta, !started && n && h("p.small.muted.skipcamp", {}, "Python, basic math and PyTorch are fresh? ", h("a", {href: `#/q/${O.worlds[1].quests[0].id}/0`}, "Skip to world 1"))),
      h("figure", {}, lineChart(new Map([["Your loss", pts]]), {W: 520, H: 270, label: "Your loss", colors: {"Your loss": "var(--gold)"}, end: true, goal}), h("figcaption", {}, stats)))),
    h("div.page", {}, h("section.times", {}, h("h2", {}, "How much time do you have?"), h("a.btn", {href: quick[0]}, `5 min: ${quick[1]}`), n && !n.boss && h("a.btn", {href: `#/q/${n.quest}/${n.step}`}, `15 min: ${n.title}`), boss && h("a.btn", {href: `#/q/${boss.id}/0`}, `45 min: ${boss.title}`)),
    h("section.park", {}, h("div", {}, h("h2", {}, "Parked thoughts"), h("p.muted.small", {}, "Write it down and stay on task. It will still be here later.")), h("div", {}, h("form", {onsubmit: guard(async e => { e.preventDefault(); if (!input.value.trim()) return; O.thoughts = (await api("thought", {text: input.value})).thoughts; input.value = ""; thoughts(O.thoughts); })}, input, h("button.btn", {}, "Park")), list))));
  keyHandler = e => { if (e.key === "Enter" && !e.target.closest("a,button")) { e.preventDefault(); cta.click(); } };
}

// ---------------------------------------------------------------- map
const ICON = {choice: "M6 6a2.2 2.2 0 1 1 3 2c-.7.3-1 .8-1 1.6M8 12.4v.1", number: "M3 6h10M3 10.5h10", lab: "M6.2 2h3.6M7 2v4L3.4 12.6A1 1 0 0 0 4.3 14h7.4a1 1 0 0 0 .9-1.4L9 6V2M5 10.5h6", code: "M5.5 4.5 2 8l3.5 3.5M10.5 4.5 14 8l-3.5 3.5"};
const icon = k => svg("svg", {viewBox: "0 0 16 16", "aria-hidden": "true"}, svg("path", {d: ICON[k]}));
const KIND = {card: "concept", choice: "question", number: "calculate", lab: "experiment", code: "code"};
function map(slug) {
  const W = O.worlds, cur = W.find(w => w.slug === slug) || W.find(w => !w.cleared) || W[0], n = W.length, px = i => 5.5 + 89 * i / (n - 1), py = i => 34 + 285 * (1 - Math.exp(-3.1 * i / (n - 1))) / (1 - Math.exp(-3.1));
  const path = k => { let d = ""; for (let i = 0; i <= (n - 1) * 10 * k; i++) d += `${i ? "L" : "M"}${px(i / 10) * 10} ${py(i / 10)}`; return d; };
  let front = W.findIndex(w => !w.cleared); if (front < 0) front = n - 1;
  const line = svg("svg", {viewBox: "0 0 1000 400", preserveAspectRatio: "none", "aria-hidden": "true"}, svg("path", {d: path(1), fill: "none", stroke: "var(--line)", "stroke-width": 4, "vector-effect": "non-scaling-stroke"}), svg("path", {d: path(front / (n - 1)), fill: "none", stroke: "var(--gold)", "stroke-width": 6, "vector-effect": "non-scaling-stroke"}));
  const did = cur.quests.filter(q => q.done === q.steps).length;
  mount(h("section.hero.map.night", {}, h("div.wrap", {}, h("h1", {}, "The descent"), h("p.muted", {style: "margin-top:10px"}, "Nothing is locked. Already know a world? Beat its boss and it counts as cleared."),
    h("div.route", {}, line, W.map((w, i) => h("button.stop" + (w.cleared ? ".clear" : w.quests.some(q => q.done) ? ".part" : ""), {style: `left:${px(i)}%;top:${py(i)}px`, "aria-pressed": w === cur ? "true" : "false", onclick: () => go(`/map/${w.slug}`)}, h("i", {}, w.cleared ? "✓" : i), h("span", {}, w.title)))))),
    h("div.page", {}, h("div.worldhead", {}, h("div", {}, h("h2", {}, cur.title), h("p.muted", {style: "margin-top:6px"}, cur.tagline)), h("p.muted.small", {}, `${did} of ${cur.quests.length} done`)),
    h("ul.quests", {}, cur.quests.map(q => { const kinds = [...new Set(q.kinds)].filter(k => k !== "card").filter((k, i, a) => a.findIndex(x => KIND[x] === KIND[k]) === i); return h("li", {class: q.boss ? "boss" : ""}, h("a", {href: `#/q/${q.id}`}, h("span.mark" + (q.done === q.steps ? ".done" : q.done ? ".part" : ""), {}, h("span", {}, q.done === q.steps ? "✓" : "")), h("b", {}, q.title), h("span.muted.small.kinds", {}, kinds.map(k => h("span", {}, icon(k), KIND[k])), q.stretch && h("span", {}, "bonus solved")), h("span.muted.small", {}, `${q.minutes} min`))); }))));
}

// ---------------------------------------------------------------- quest
async function quest(id, at) {
  const v = view, q = await api("quest?id=" + encodeURIComponent(id)); if (v !== view) return;
  let i = at != null ? +at : q.steps.findIndex(s => !s.state.done); if (!(i >= 0 && i < q.steps.length)) i = 0;
  const s = q.steps[i], last = i === q.steps.length - 1;
  const next = guard(async () => { if (!last) return go(`/q/${id}/${i + 1}`); await refresh(); const w = O.worlds.find(w => w.slug === q.world.slug), k = w.quests.findIndex(x => x.id === id), n = w.quests[k + 1]; go(n ? `/q/${n.id}` : "/map"); });
  const head = h("div.qhead", {}, h("a.btn.plain", {href: `#/map/${q.world.slug}`}, "Back"), h("h1", {}, q.title), h("div.segs", {role: "group", "aria-label": "Steps"}, q.steps.map((x, j) => h("button" + (x.state.done ? ".done" : "") + (j === i ? ".here" : ""), {"aria-label": `Step ${j + 1}, ${KIND[x.kind]}${x.state.done ? ", done" : ""}`, "aria-current": j === i ? "step" : null, onclick: () => go(`/q/${id}/${j}`)}, h("i")))));
  const mark = () => { s.state.done = true; head.querySelectorAll(".segs button")[i].classList.add("done"); };
  const label = last ? "Finish quest" : "Next";
  if (s.kind === "card") card(head, s, async () => { if (!s.state.done) await api("done", {step: s.id}); await next(); }, label);
  else if (s.kind === "code" || s.kind === "lab") bench(head, s, {next, label, mark, boss: q.boss, world: q.world.title});
  else question(head, s, {next, label, mark});
  if (q.needs.length) $(".side, .solo")?.append(h("p.needs.small.muted", {}, "Builds on ", q.needs.flatMap((n, j) => [j ? " and " : "", h("a", {href: `#/q/${n.id}/0`}, n.title), n.done ? " ✓" : ""])));
  main.focus({preventScroll: true}); scrollTo(0, 0);
}
const snippet = code => h("pre.night", {tabindex: 0}, h("code", {}, highlight(code)));
function formula(parts) {
  const say = h("p", {role: "status"}, "Tap a piece to see what it means."), seen = new Set(), count = parts.filter(p => p[1]).length;
  const row = h("div.pieces", {}, parts.map(([t, why], i) => why ? h("button", {"aria-pressed": "false", onclick: e => { row.querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b === e.currentTarget)); e.currentTarget.classList.add("seen"); seen.add(i);
    say.replaceChildren(h("strong", {}, t.trim() + "  "), why, seen.size === count ? h("span.muted", {}, "  You have opened every box. Now read the formula once in your own words.") : ""); }}, t) : h("span", {}, t)));
  return h("div.formula", {}, row, say);
}
function card(head, s, next, label) {
  const b = h("button.btn.go", {onclick: guard(next)}, label, h("kbd", {}, "Enter"));
  mount(head, h("article.solo", {}, h("h2", {}, s.title), mdiv(s.body), s.formula && formula(s.formula), s.code && snippet(s.code), s.widget && widgets[s.widget](), h("div.row", {}, b)));
  keyHandler = e => { if (e.key === "Enter" && !e.target.closest("button,a")) { e.preventDefault(); b.click(); } };
}
// Choice and number questions. onDone(result) for reviews.
function question(head, s, {next, label, mark, review}) {
  const box = h("div"), after = h("div", {"aria-live": "polite"}); let done = false;
  const show = (r, v) => { done = true;
    if (s.kind === "choice") box.querySelectorAll(".opt").forEach((b, j) => { b.disabled = true; if (j === r.answer) { b.classList.add("right"); b.append(h("em", {}, "Correct")); } else if (j === +v) { b.classList.add("wrong"); b.append(h("em", {}, "Your pick")); } });
    else { box.querySelector("input").disabled = true; box.querySelector("button")?.remove(); }
    const nb = h("button.btn.go", {onclick: next}, label, h("kbd", {}, "Enter")), was = r.ok ?? (s.kind === "choice" ? +v === r.answer : null);
    after.replaceChildren(h("div.why", {}, h("h3", {}, was == null ? `Answer: ${fmt(r.answer)} ${s.unit || ""}` : was ? "Right" : s.kind === "number" ? `Not quite. It is ${fmt(r.answer)} ${s.unit || ""}` : "Good to know now", r.xp ? h("span.muted", {style: "font-weight:500"}, `  +${r.xp} XP`) : null), mdiv(r.why), was === false && r.ok != null && h("p.muted.small", {style: "margin-top:10px"}, "This one comes back in a day.")), h("div.row", {}, nb));
    nb.scrollIntoView({block: "nearest"}); };
  const send = guard(async v => { if (done) return; const r = await api("answer", {step: s.id, value: v, review}); show(r, v); mark?.(); if (!review) await refresh(); });
  if (s.kind === "choice") box.append(h("div.opts", {}, s.options.map((o, j) => h("button.opt", {onclick: () => send(j)}, h("kbd", {}, j + 1), h("span", {html: md(o).replace(/^<p>|<\/p>$/g, "")})))));
  else { const inp = h("input", {type: "text", inputmode: "decimal", "aria-label": "Your answer", autocomplete: "off"}); box.append(h("form.num", {onsubmit: e => { e.preventDefault(); inp.value.trim() && send(inp.value.trim()); }}, inp, s.unit && h("span", {}, s.unit), h("button.btn.go", {}, "Check"))); setTimeout(() => inp.focus(), 0); }
  mount(head, h("article.solo", {}, h("div.q", {html: md(s.q)}), s.code && snippet(s.code), box, after));
  if (s.solution && !review) { if (s.kind === "number") box.querySelector("input").value = s.state.answer ?? ""; show(s.solution, s.state.answer); }
  keyHandler = e => { if (e.key === "Enter" && done && !e.target.closest("button,a")) { e.preventDefault(); next(); } else if (s.kind === "choice" && !done && +e.key >= 1 && +e.key <= s.options.length) send(+e.key - 1); };
}

// ---------------------------------------------------------------- running code
function runner(out, status, hooks = {}) {
  let job = null, dead = false; cleanup.push(() => { dead = true; if (job) api("stop", {job}).catch(() => {}); });
  const stop = () => job && api("stop", {job}).catch(() => {});
  async function run(body) {
    if (job) await stop();
    const pre = h("pre"), charts = h("div"); out.replaceChildren(charts, pre); const tracks = new Map(); let cnt = 0, since = 0, dirty = false, chars = 0; const t0 = performance.now();
    let id; try { id = job = (await api("run", body)).job; } catch (e) { toast(e.message); return null; }
    hooks.state?.(true); const tick = setInterval(() => status.textContent = `Running, ${((performance.now() - t0) / 1000).toFixed(0)} s`, 250); status.textContent = "Running";
    let final = null;
    try { while (!final && !dead) {
      const r = await api(`job?id=${id}&since=${since}`); since += r.events.length; if (job !== id) return null;
      for (const e of r.events) {
        if (e.t === "out" || e.t === "err" || e.t === "error") { if (chars < 3e5) { chars += e.s.length; const lastN = pre.lastChild, cls = e.t === "out" ? "" : e.t === "error" ? "err" : "muted"; if (lastN && lastN.className === cls) lastN.append(e.s); else pre.append(h("span", {class: cls}, e.s)); if (e.t === "error") pre.append("\n"); } }
        else if (e.t === "track") { const x = e.step ?? cnt++; for (const [k, y] of Object.entries(e.vals)) { if (!tracks.has(k)) tracks.set(k, []); tracks.get(k).push([x, y]); } dirty = true; }
        else if (e.t === "show") out.append(heatmap(e)); else if (e.t === "test") hooks.test?.(e); else if (e.t === "done") final = e;
      }
      if (dirty) { dirty = false; const thin = new Map([...tracks].map(([k, p]) => { const m = Math.ceil(p.length / 600); return [k, m > 1 ? p.filter((_, i) => i % m === 0 || i === p.length - 1) : p]; })); charts.replaceChildren(lineChart(thin)); }
      if (r.finished && !final) final = {ok: false};
      if (!final) await new Promise(r => setTimeout(r, 120));
    } } catch (e) { toast(e.message); }
    clearInterval(tick); if (job === id) job = null; hooks.state?.(false); if (dead) return null;
    status.textContent = final ? (final.stopped ? "Stopped" : `Finished in ${fmt(final.secs || 0)} s`) : ""; if (!pre.textContent && !tracks.size && !out.querySelector(".heat") && final?.ok && !final.tested) pre.append(h("span.muted", {}, "No output. Use print(), track() or show().")); return final;
  }
  return {run, stop};
}
const saver = step => { let t; const f = c => { clearTimeout(t); t = setTimeout(() => api("draft", {step, code: c}).catch(() => {}), 700); }; return f; };

function bench(head, s, {next, label, mark, boss, world, exam, onPass}) {
  const lab = s.kind === "lab", out = h("div.out", {tabindex: 0, "aria-label": "Output"}, h("p.muted.small", {}, lab ? "Commit to a prediction, then run it." : "Run executes your code as it is. Submit checks it against hidden tests.")), status = h("span.status", {role: "status"}), result = h("div", {"aria-live": "polite"}), side = h("div.side"), edBox = h("div.ed.night");
  const checks = !lab && h("ul.checks", {}, s.checks.map(c => h("li", {}, h("span.dot"), h("span", {}, c.label)))), R = runner(out, status, {state: on => { stopB.hidden = !on; }, test: e => { const j = s.checks.findIndex(c => c.label === e.label); let li = checks.children[j]; if (!li) { li = h("li", {}, h("span.dot"), h("span", {}, e.label)); checks.prepend(li); li.dataset.extra = 1; } li.className = e.ok ? "ok" : "no"; li.firstChild.textContent = e.ok ? "✓" : "✕"; li.lastChild.replaceChildren(e.label, e.msg ? h("span.msg", {}, e.msg) : ""); }});
  const ed = () => editor.get(), stopB = h("button.btn", {onclick: R.stop, hidden: true}, "Stop");
  const free = () => R.run({mode: "run", step: s.id, code: ed()});
  const submit = guard(async () => {
    [...checks.children].forEach(li => { if (li.dataset.extra) li.remove(); else { li.className = ""; li.firstChild.textContent = ""; li.querySelector(".msg")?.remove(); } }); result.replaceChildren();
    const f = await R.run({mode: "submit", step: s.id, code: ed()}); if (!f) return; const o = f.outcome;
    if (o?.passed) { mark?.(); if (onPass) return onPass(); await refresh();
      result.replaceChildren(h("div.verdict", {}, h("h3", {}, boss ? `${world} cleared` : "Solved"), h("span", {}, [o.xp ? `+${o.xp} XP` : "", o.hasStretch ? (o.stretch ? "Bonus solved too" : "Bonus still open") : ""].filter(Boolean).join(". ")), h("button.btn", {onclick: next}, label))); extras(true); }
    else if (!f.stopped) result.replaceChildren(h("div.verdict.fail", {}, h("span", {}, h("strong", {}, "Not yet. "), f.tested ? "The red line tells you what broke. Change one thing, then submit again." : "Your code stopped before the checks. The output shows where.")));
    result.scrollIntoView({block: "nearest"}); });
  const commit = guard(async () => { const f = await R.run({mode: "lab", step: s.id, code: ed()}); const o = f?.outcome; if (o?.passed) { mark(); await refresh(); reveal(o); } });
  const reveal = o => { side.querySelectorAll(".opt").forEach((b, j) => { b.disabled = true; b.querySelector("em")?.remove(); b.classList.toggle("right", j === o.answer); if (j === o.answer) b.append(h("em", {}, "What happened")); else if (b.classList.contains("sel")) b.append(h("em", {}, "Your guess")); });
    result.replaceChildren(h("div.why", {}, h("h3", {}, o.right ? "Predicted correctly" : "A surprise. Those teach the most", o.xp ? h("span.muted", {style: "font-weight:500"}, `  +${o.xp} XP`) : null), mdiv(o.why)), h("div.row", {style: "margin-top:16px"}, h("button.btn.go", {onclick: next}, label), h("span.muted.small", {}, "Or change the code and run it again."))); result.scrollIntoView({block: "nearest"}); };
  const hintBox = h("div"), extra = h("div.bar", {style: "margin-top:18px"});
  const hints = shown => { const left = s.hints - shown.length; hintBox.replaceChildren(s.hints ? h("h3", {}, "Hints") : "", ...shown.map(t => h("div.hint", {html: md(t)})), left ? h("button.btn", {onclick: guard(async () => { const r = await api("hint", {step: s.id}); hints(r.shown); })}, shown.length ? "Next hint" : "Get a hint", h("span.muted.small", {}, s.state.done ? "free now" : "−10 XP")) : ""); };
  const extras = done => extra.replaceChildren(...[done && !exam && h("button.btn", {onclick: guard(async () => { const r = await api("solution?step=" + s.id), d = h("dialog.cmp", {}, h("h2", {}, "Two ways to solve it"), h("p.muted", {style: "margin:8px 0 18px"}, "What is different, and why?"), h("div.two", {}, h("div", {}, h("h3", {}, "Yours"), snippet(ed())), h("div", {}, h("h3", {}, "One other way"), snippet(r.code))), h("div.row", {}, h("button.btn.go", {onclick: () => d.close()}, "Close"))); d.addEventListener("close", () => d.remove()); document.body.append(d); d.showModal(); })}, "Compare solutions"), !exam && h("button.btn.plain", {onclick: guard(async () => { const nb = await api("notebook?step=" + s.id), a = h("a", {href: URL.createObjectURL(new Blob([JSON.stringify(nb, null, 1)], {type: "application/x-ipynb+json"})), download: s.id.replaceAll(".", "-") + ".ipynb"}); a.click(); URL.revokeObjectURL(a.href); toast("Notebook saved. In Colab: File, Upload notebook."); })}, "Export for Colab"), h("button.btn.plain", {onclick: () => { if (confirm("Replace your code with the starter code?")) editor.set(s.starter); }}, done ? "Rebuild from memory" : "Reset code")].filter(Boolean));
  side.append(h("h2", {}, s.title), mdiv(s.brief));
  let runB;
  if (lab) { const committed = s.state.answer != null; runB = h("button.btn.go", {disabled: !committed, onclick: () => s.state.done ? free() : commit()}, "Run", h("kbd", {}, "Ctrl ↵"));
    side.append(h("h3", {}, s.q), h("div.opts", {style: "margin-top:12px"}, s.options.map((o, j) => h("button.opt" + (s.state.answer === j ? ".sel" : ""), {onclick: guard(async e => { const b = e.currentTarget; await api("answer", {step: s.id, value: j}); s.state.answer = j; side.querySelectorAll(".opt").forEach(x => x.classList.toggle("sel", x === b)); runB.disabled = false; runB.focus(); })}, h("span", {html: md(o).replace(/^<p>|<\/p>$/g, "")})))), result); }
  else { side.append(result, h("h3", {}, "What gets checked"), checks); if (!exam) { side.append(hintBox); hints(s.shown); } }
  side.append(extra);
  const go2 = () => lab ? (!runB.disabled && runB.click()) : free();
  const bar = h("div.bar", {}, lab ? runB : [h("button.btn", {onclick: free}, "Run", h("kbd", {}, "Ctrl ↵")), h("button.btn.go", {onclick: submit}, "Submit", h("kbd", {}, "Ctrl ⇧ ↵"))], stopB, status);
  mount(head, h("div.bench", {}, side, h("div.work", {}, edBox, bar, out)));
  const editor = createEditor(edBox, s.draft ?? s.starter, {onRun: go2, onSubmit: lab ? go2 : submit, onChange: saver(s.id), label: `Code for ${s.title}`}); cleanup.push(() => { api("draft", {step: s.id, code: editor.get()}).catch(() => {}); editor.destroy(); });
  extras(s.state.done); if (lab && s.state.done && s.solution) reveal({...s.solution, right: s.state.answer === s.solution.answer});
}

// ---------------------------------------------------------------- sandbox
const SAMPLES = {
  "Empty": "# torch, nn, F, math and np are loaded.\n# Extras: track(step, loss=…), show(tensor), TinyGPT, char_data(), DEVICE\nx = torch.randn(8, 8)\nshow(x @ x.T, \"x xᵀ\")\n",
  "Train a tiny GPT": "tr, va, V, decode = char_data()\nm = TinyGPT(V, block=64, dim=128, layers=2).to(DEVICE)\nopt = torch.optim.AdamW(m.parameters(), lr=2e-3)\nfor step in range(400):\n    x, y = get_batch(tr, 64, 64)\n    loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())\n    opt.zero_grad(); loss.backward(); opt.step()\n    if step % 10 == 0: track(step, train=loss.item())\n    if step % 50 == 0: track(step, val=val_loss(m, va, 64))\n\nx = torch.zeros(1, 1, dtype=torch.long, device=DEVICE)\nwith torch.no_grad():\n    for _ in range(300):\n        p = (m(x[:, -64:])[:, -1] / 0.8).softmax(-1)\n        x = torch.cat([x, torch.multinomial(p, 1)], 1)\nprint(decode(x[0]))\n",
  "Watch grokking": "# (a + b) mod 59. Training accuracy hits 100 % early. When does the model start to understand?\n# What happens with weight_decay=0?\nP = 59\na, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing=\"ij\")\nX = torch.stack([a.flatten(), b.flatten()], 1).to(DEVICE); Y = X.sum(1) % P\nperm = torch.randperm(P * P); cut = int(0.4 * P * P); tr, te = perm[:cut], perm[cut:]\nm = nn.Sequential(nn.Embedding(P, 128), nn.Flatten(), nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, P)).to(DEVICE)\nopt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1.0)\nfor step in range(8000):\n    loss = F.cross_entropy(m(X[tr]), Y[tr])\n    opt.zero_grad(); loss.backward(); opt.step()\n    if step % 50 == 0:\n        with torch.no_grad():\n            track(step, train=(m(X[tr]).argmax(1) == Y[tr]).float().mean(), test=(m(X[te]).argmax(1) == Y[te]).float().mean())\n",
};
async function sandbox() {
  const v = view, d = await api("draft?step=sandbox"); if (v !== view) return; const out = h("div.out", {tabindex: 0, "aria-label": "Output"}, h("p.muted.small", {}, "Output, live charts and tensors appear here.")), status = h("span.status", {role: "status"}), stopB = h("button.btn", {hidden: true}, "Stop"), R = runner(out, status, {state: on => stopB.hidden = !on}); stopB.onclick = R.stop;
  const edBox = h("div.ed.night"), run = () => R.run({mode: "run", step: "sandbox", code: editor.get()});
  mount(h("div.bench", {}, h("div.side", {}, h("h2", {}, "Sandbox"), h("p", {}, "Real PyTorch, no goal, no points. Try the thing you just wondered about."), h("h3", {}, "Starting points"), h("div.opts", {style: "margin-top:8px"}, Object.keys(SAMPLES).map(k => h("button.opt", {onclick: () => { if (editor.get().trim() && !Object.values(SAMPLES).includes(editor.get()) && !confirm("Replace the code in the editor?")) return; editor.set(SAMPLES[k]); editor.focus(); }}, k))), h("p.muted.small", {style: "margin-top:20px"}, O.device.gpu ? `Running on ${O.device.gpu}, PyTorch ${O.device.torch}.` : O.device.device ? `Running on the CPU, PyTorch ${O.device.torch}.` : "")),
    h("div.work", {}, edBox, h("div.bar", {}, h("button.btn.go", {onclick: run}, "Run", h("kbd", {}, "Ctrl ↵")), stopB, status), out)));
  const editor = createEditor(edBox, d.code || SAMPLES.Empty, {onRun: run, onSubmit: run, onChange: saver("sandbox"), label: "Sandbox code"}); cleanup.push(() => editor.destroy());
}

// ---------------------------------------------------------------- review
async function review() {
  const v = view, {cards} = await api("review"); if (v !== view) return; let i = 0;
  const step = async () => { if (i >= cards.length) { await refresh(); keyHandler = null; return mount(h("div.solo", {}, h("h2", {}, cards.length ? "Refreshed" : "Nothing due"), h("p.body", {}, cards.length ? "What you got right comes back later each time. What you missed comes back tomorrow." : "Questions you have answered come back here after 1, 3, 7, 21 and 60 days, just before you would forget them."), h("div.row", {}, h("a.btn.go", {href: "#/"}, "Back to today")))); }
    const c = cards[i++]; question(h("div.qhead", {}, h("span.muted", {}, `${c.world}, ${i} of ${cards.length}`)), c, {next: step, label: i === cards.length ? "Finish" : "Next", review: true}); };
  step();
}

// ---------------------------------------------------------------- exam
const clock = (deadline, now, onEnd) => { const e = h("span.clock", {role: "timer"}), off = Date.now() / 1000 - now, f = () => { const s = Math.max(0, deadline - (Date.now() / 1000 - off)); e.textContent = `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`; if (s <= 0) { clearInterval(t); setTimeout(onEnd, 5500); } }, t = setInterval(f, 1000); cleanup.push(() => clearInterval(t)); f(); return e; };
const act = guard(async (action, x = {}) => { await api("exam", {action, ...x}); route(); });
async function exam(part) {
  const v = view, E = await api("exam"); if (v !== view) return; const P = E.practical, T = E.theory, C = E.capstone;
  if (E.stage !== "none" && T.status === "running") return theoryPart(E);
  if (part && P?.status === "running" && P.tasks.some(t => t.id === part)) return practicalPart(E, part);
  if (part === "capstone" && C?.task) return bench(h("div.tasktabs", {}, h("a.btn.plain", {href: "#/exam"}, "Back to the exam"), h("span.muted.small", {}, "No time limit. Submitting takes a few minutes, because six runs are repeated.")), {...C.task, hints: 0}, {exam: true, onPass: () => { toast("Your claim survived."); go("/exam"); }});
  const S = {ready: "", locked: "Opens after the previous part", running: "Running", passed: "Passed", failed: "Not passed"};
  const row = (t, d, st, extra) => h("div.part", {}, h("div", {}, h("h3", {}, t), h("p.muted", {style: "margin-top:4px"}, d)), h("div.bar", {}, st && h("span.status", {}, st), extra));
  const none = E.stage === "none", failed = !none && (T.status === "failed" || P.status === "failed"), weak = T?.by_domain ? Object.entries(T.by_domain).filter(([, x]) => x[0] < x[1]).map(([d]) => O.worlds.find(w => w.slug === d)?.title) : [];
  mount(h("div.page", {}, E.credential ? h("div.cred", {}, h("img", {src: `/credentials/${E.credential.id}/badge.svg`, alt: "Your badge", width: 220, height: 220}), h("div", {}, h("h1", {}, "You did it"), h("p", {style: "margin-top:14px;max-width:60ch"}, "Your certificate contains your research project, your code and your results. Anyone with Descent can rerun it all and check. It is self-issued and not accredited; its strength is that it can be reproduced."), h("div.row", {}, h("a.btn.go", {href: `/credentials/${E.credential.id}/certificate.html`, target: "_blank"}, "Open certificate"), h("a.btn", {href: `/credentials/${E.credential.id}/credential.json`, download: "credential.json"}, "Evidence file"), h("a.btn", {href: `/credentials/${E.credential.id}/badge.svg`, download: "descent-badge.svg"}, "Badge")))) :
    [h("h1", {}, "The exam"), h("p", {style: "margin-top:12px;max-width:65ch"}, "Three parts, on different days if you like. No hints. New questions on every attempt. In the end you hold a certificate that others can rerun.")],
    h("div.parts", {}, row("1. Theory", `26 questions from all 13 worlds, ${E.minutes?.[0] ?? 40} minutes, 75 % to pass. Paper and calculator welcome.`, none ? "" : S[T.status] + (T.score != null ? `, ${Math.round(T.score * 100)} %` : ""), T?.status === "ready" && h("button.btn.go", {onclick: () => act("theory")}, "Start theory")),
      row("2. Practice", `Build, debug, analyse, train: 4 tasks, ${E.minutes?.[1] ?? 150} minutes, 3 of 4 to pass.`, none ? "" : S[P.status] + (P.tasks?.length && P.status !== "running" ? `, ${P.tasks.filter(t => t.passed).length} of 4` : ""), P?.status === "ready" ? h("button.btn.go", {onclick: () => act("practical")}, "Start practice") : P?.status === "running" && h("a.btn.go", {href: `#/exam/${(P.tasks.find(t => !t.passed) || P.tasks[0]).id}`}, "Continue")),
      row("3. Research project", "Your own hypothesis, experiment and claim. The app repeats your runs with fresh seeds. No time limit.", none ? "" : S[C.status], C?.status === "ready" && h("a.btn.go", {href: "#/exam/capstone"}, "Open project"))),
    C?.status === "passed" && !E.credential && (() => { const i = h("input", {type: "text", placeholder: "Name on the certificate", "aria-label": "Name on the certificate", maxlength: 80}); return h("form", {style: "display:flex;gap:8px;max-width:520px", onsubmit: e => { e.preventDefault(); act("issue", {name: i.value}); }}, i, h("button.btn.go", {}, "Issue certificate")); })(),
    failed && h("div", {}, weak.length ? h("p", {}, `Worth another look: ${weak.join(", ")}.`) : null, h("button.btn.go", {onclick: () => act("new")}, "New attempt with new tasks")),
    none && (O.examOpen ? h("button.btn.go.big", {onclick: () => act("new")}, "Register for the exam") : h("div", {}, h("h2", {}, "Beat every boss to unlock it"), h("ul.bosses", {style: "margin-top:14px"}, O.worlds.filter(w => !w.optional).map(w => h("li", {}, h("a", {href: `#/q/${w.quests.at(-1).id}`}, w.quests.at(-1).title.replace("Boss: ", "")), w.cleared ? " ✓" : "")))))));
}
function theoryPart(E) {
  const Q = E.theory.questions, A = E.theory.answers; let i = Math.max(0, A.findIndex(a => a == null)); const box = h("div"), jump = h("div.jump", {role: "group", "aria-label": "Questions"});
  const save = v => { A[i] = v; api("exam", {action: "answer", i, value: v}).catch(e => toast(e.message)); };
  const draw = () => { const q = Q[i]; jump.replaceChildren(...Q.map((_, j) => h("button" + (A[j] != null && A[j] !== "" ? ".set" : ""), {"aria-current": j === i ? "true" : null, "aria-label": `Question ${j + 1}${A[j] != null && A[j] !== "" ? ", answered" : ""}`, onclick: () => { i = j; draw(); }}, j + 1)));
    const inp = q.kind === "number" && h("input", {type: "text", inputmode: "decimal", "aria-label": "Your answer", value: A[i] ?? "", onchange: e => save(e.target.value.trim())}), move = d => { if (inp && inp.value.trim() !== (A[i] ?? "")) save(inp.value.trim()); i = Math.min(Q.length - 1, Math.max(0, i + d)); draw(); };
    box.replaceChildren(h("div.q", {html: md(q.q)}), q.kind === "choice" ? h("div.opts", {}, q.options.map((o, j) => h("button.opt" + (A[i] === j ? ".sel" : ""), {onclick: () => { save(j); draw(); }}, h("kbd", {}, j + 1), h("span", {html: md(o).replace(/^<p>|<\/p>$/g, "")})))) : h("form.num", {onsubmit: e => { e.preventDefault(); move(1); }}, inp, q.unit && h("span", {}, q.unit)),
      h("div.row", {}, h("button.btn", {onclick: () => move(-1), disabled: !i}, "Previous"), i < Q.length - 1 ? h("button.btn.go", {onclick: () => move(1)}, "Next") : h("button.btn.go", {onclick: () => { if (inp) save(inp.value.trim()); const open = A.filter(a => a == null || a === "").length; if (confirm(open ? `${open} questions are still open. Hand in anyway?` : "Hand in now?")) setTimeout(() => act("finish"), 200); }}, "Hand in"))); inp && inp.focus(); };
  mount(h("div.tasktabs", {}, h("h1", {style: "font-size:1.0625rem"}, "Theory"), clock(E.theory.deadline, E.now, route), jump), h("article.solo", {style: "padding-top:5vh"}, box)); draw();
}
function practicalPart(E, id) {
  const T = E.practical.tasks, t = T.find(x => x.id === id);
  bench(h("div.tasktabs", {}, h("a.btn.plain", {href: "#/exam"}, "Exam"), T.map(x => h("a.btn", {href: `#/exam/${x.id}`, "aria-current": x === t ? "page" : null}, x.slot, x.passed ? " ✓" : "")), clock(E.practical.deadline, E.now, route), h("button.btn.plain", {onclick: () => confirm("End the practical exam now?") && api("exam", {action: "hand_in"}).then(() => go("/exam"), e => toast(e.message))}, "Hand in")), {...t, hints: 0}, {exam: true, onPass: async () => { toast("Task solved"); const n = (await api("exam")).practical, o = n.tasks.find(x => !x.passed); go(n.status === "running" && o ? `/exam/${o.id}` : "/exam"); }});
}

// ---------------------------------------------------------------- router
const route = guard(async () => {
  clear(); const [, p = "", a, b] = location.hash.split("/"); const v = view; await refresh(); if (v !== view) return;
  if (p === "q") await quest(a, b); else if (p === "map") map(a); else if (p === "lab") await sandbox(); else if (p === "review") await review(); else if (p === "exam") await exam(a); else today();
  document.title = (main.querySelector("h1,h2")?.textContent || "Today") + " · Descent"; if (p !== "q") scrollTo(0, 0);
});
addEventListener("hashchange", route); route();
