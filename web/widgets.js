// Hands-on toys inside concept cards.
import {h, svg} from "/ui.js";
const slider = (name, min, max, step, val, f) => { const o = h("output", {}, val + ""), i = h("input", {type: "range", min, max, step, value: val, "aria-label": name, oninput: () => { o.textContent = i.value; f(); }}); i.value = val; return {el: h("label", {}, name, i, o), get v() { return +i.value; }}; };
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function softmax() {
  const names = ["cat", "dog", "fish", "car"], base = [3, 2, 1, -1], bars = h("div.bars"), note = h("p.small", {style: "margin-top:14px"});
  const draw = () => { const e = base.map((x, i) => Math.exp((i ? x : a.v) / T.v)), s = e.reduce((x, y) => x + y), p = e.map(x => x / s);
    bars.replaceChildren(...p.map((v, i) => h("div", {}, h("span", {}, (v * 100).toFixed(0) + "%"), h("i", {style: `height:${v * 105 + 1}px;${i ? "opacity:.45" : ""}`}), names[i])));
    note.textContent = `The right answer is "cat". Loss = −ln ${p[0].toFixed(3)} = ${(-Math.log(p[0])).toFixed(2)}`; };
  const a = slider("Logit of cat", -4, 8, .5, 3, () => draw()), T = slider("Temperature", .2, 5, .1, 1, () => draw()); draw();
  return h("div.wg", {}, bars, a.el, T.el, note);
}

function descent() {
  const W = 620, H = 250, c = h("canvas", {width: W * 2, height: H * 2, role: "img", "aria-label": "Path of gradient descent through a narrow valley"}), g = c.getContext("2d"), note = h("p.small", {style: "margin-top:12px"}), kx = .06, ky = 1;
  const X = x => (x + 11) / 22 * W, Y = y => H / 2 - y * 34;
  const draw = () => { g.setTransform(2, 0, 0, 2, 0, 0); g.fillStyle = css("--bg"); g.fillRect(0, 0, W, H); g.strokeStyle = css("--line"); g.lineWidth = 1.2;
    for (let l = .1; l < 8; l *= 1.7) { g.beginPath(); g.ellipse(X(0), Y(0), Math.sqrt(2 * l / kx) * W / 22, Math.sqrt(2 * l / ky) * 34, 0, 0, 7); g.stroke(); }
    let x = -9.5, y = 2.4, vx = 0, vy = 0, n = 0; g.strokeStyle = css("--plum"); g.lineWidth = 2; g.beginPath(); g.moveTo(X(x), Y(y)); const pts = [];
    for (; n < 80; n++) { vx = m.v * vx - lr.v * kx * x; vy = m.v * vy - lr.v * ky * y; x += vx; y += vy; if (Math.abs(y) > 60) break; g.lineTo(X(x), Y(y)); pts.push([x, y]); } g.stroke();
    g.fillStyle = css("--plum"); for (const [a, b] of pts) { g.beginPath(); g.arc(X(a), Y(b), 2.6, 0, 7); g.fill(); }
    g.fillStyle = css("--gold"); g.strokeStyle = css("--ink"); g.beginPath(); g.arc(X(0), Y(0), 6, 0, 7); g.fill(); g.stroke();
    const L = .5 * (kx * x * x + ky * y * y); note.textContent = n < 80 || L > 5 ? "Exploded. Every step overshoots further than the last one." : `Loss after 80 steps: ${L.toFixed(4)}` + (L > .05 ? ". Still on the way." : ". Arrived."); };
  const lr = slider("Learning rate", .02, 2.4, .02, .2, () => draw()), m = slider("Momentum", 0, .95, .05, 0, () => draw()); draw();
  return h("div.wg", {}, c, lr.el, m.el, note);
}

function bpe() {
  const start = [..."low lower lowest slow slower"], box = h("div.toks"), note = h("p.small", {style: "margin-top:12px"}); let t, last, n;
  const draw = () => box.replaceChildren(...t.map(x => h("span" + (x === last ? ".new" : ""), {}, x.replace(/ /g, "␣"))));
  const pair = () => { const c = new Map(); for (let i = 0; i + 1 < t.length; i++) { const k = t[i] + "\0" + t[i + 1]; c.set(k, (c.get(k) || 0) + 1); } return [...c].sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : 1))[0]; };
  const reset = () => { t = [...start]; last = null; n = 0; draw(); note.textContent = `${t.length} tokens, one per character.`; };
  const step = () => { const p = pair(); if (!p || p[1] < 2) { note.textContent = "No pair occurs twice any more. Done."; return; } const [a, b] = p[0].split("\0"), o = []; for (let i = 0; i < t.length; i++) if (t[i] === a && t[i + 1] === b) { o.push(a + b); i++; } else o.push(t[i]); t = o; last = a + b; n++; draw(); note.textContent = `Merge ${n}: "${a}" + "${b}" occurred ${p[1]} times. ${t.length} tokens left.`; };
  reset(); return h("div.wg", {}, box, h("div.btns", {}, h("button.btn", {onclick: step}, "Merge the top pair"), h("button.btn.plain", {onclick: reset}, "Start over")), note);
}

function attention() {
  const w = ["The", "cat", "sat", "because", "it", "was", "tired"], n = w.length, S = [[4, 1, 0, 0, 0, 0, 0], [6, 9, 2, 0, 1, 0, 4], [1, 9, 5, 0, 3, 0, 2], [1, 3, 7, 5, 1, 2, 4], [1, 12, 2, 2, 5, 0, 7], [0, 5, 1, 2, 9, 4, 5], [1, 10, 1, 3, 8, 3, 6]], box = h("div.att", {style: `grid-template-columns:70px repeat(${n},minmax(0,1fr))`});
  const cb = (l, on) => { const i = h("input", {type: "checkbox", onchange: () => draw(), style: "width:20px;height:20px;accent-color:var(--plum)"}); i.checked = on; return {i, el: h("label", {style: "display:flex;gap:9px"}, i, l)}; };
  const mask = cb("Causal mask", true), sc = cb("Scale by √d", true);
  const draw = () => { box.replaceChildren(h("b"), ...w.map(x => h("b", {}, x))); S.forEach((r, i) => { const e = r.map((v, j) => mask.i.checked && j > i ? 0 : Math.exp(v / (sc.i.checked ? 3 : .8))), s = e.reduce((a, b) => a + b); box.append(h("b", {style: "text-align:right;padding-right:8px"}, w[i]), ...e.map(v => { const p = v / s; return h("i", {title: p.toFixed(2), style: `background:color-mix(in oklch,var(--gold) ${Math.round(p * 100)}%,var(--bg));${p > .45 ? "color:oklch(.25 .06 320)" : ""}`}, p < .005 ? "" : p > .995 ? "1" : p.toFixed(2).slice(1)); })); }); };
  draw(); return h("div.wg", {}, box, h("div.btns", {}, mask.el, sc.el), h("p.small", {style: "margin-top:12px"}, "Row = who is asking. Follow the row \"it\". (Made-up scores)"));
}

function roc() {
  const W = 620, H = 190, s = svg("svg", {viewBox: `0 0 ${W} ${H}`, style: "width:100%;display:block", role: "img", "aria-label": "Score distributions of harmless and harmful requests"}), note = h("p.small", {style: "margin-top:12px"}), X = x => (x + 4) / 10 * W, pdf = (x, m) => Math.exp(-((x - m) ** 2) / 2), erf = x => { const t = 1 / (1 + .3275911 * Math.abs(x)), y = 1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x); return x < 0 ? -y : y; }, sf = (x, m) => .5 * (1 - erf((x - m) / Math.SQRT2));
  const curve = (m, c) => { let d = `M0 ${H}`; for (let x = -4; x <= 6; x += .1) d += `L${X(x)} ${H - pdf(x, m) * 160}`; return svg("path", {d: d + `L${W} ${H}Z`, fill: `color-mix(in oklch, ${c} 30%, transparent)`, stroke: c, "stroke-width": 2}); };
  const line = svg("line", {y1: 0, y2: H, stroke: "var(--ink)", "stroke-width": 3});
  const draw = () => { s.replaceChildren(curve(0, "var(--s1)"), curve(d.v, "var(--s2)"), line); line.setAttribute("x1", X(t.v)); line.setAttribute("x2", X(t.v)); note.textContent = `Harm caught: ${(sf(t.v, d.v) * 100).toFixed(0)} %. Harmless requests blocked: ${(sf(t.v, 0) * 100).toFixed(1)} %.`; };
  const t = slider("Threshold", -3, 5, .1, 1, () => draw()), d = slider("Classifier skill", 0, 4, .1, 2, () => draw()); draw();
  return h("div.wg", {}, h("div.legend", {}, h("span", {}, h("i", {style: "background:var(--s1)"}), "harmless"), h("span", {}, h("i", {style: "background:var(--s2)"}), "harmful")), s, t.el, d.el, note);
}
export const widgets = {softmax, descent, bpe, attention, roc};
