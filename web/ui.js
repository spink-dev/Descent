// Small helpers: DOM, API, mini-markdown, charts.
export const $ = (s, r = document) => r.querySelector(s);
export function h(tag, props = {}, ...kids) {
  const [t, ...cls] = tag.split("."); const e = document.createElement(t || "div"); if (cls.length) e.className = cls.join(" ");
  for (const [k, v] of Object.entries(props || {})) {
    if (v == null || v === false) continue;
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v); else if (k === "html") e.innerHTML = v; else if (k === "style") e.style.cssText = v;
    else if (k === "value") e.value = v; else e.setAttribute(k, v === true ? "" : v);
  }
  e.append(...kids.flat().filter(k => k != null && k !== false)); return e;
}
const token = $("meta[name=token]").content;
export async function api(path, body) {
  let r; try { r = await fetch("/api/" + path, {method: body ? "POST" : "GET", headers: {"X-Descent-Token": token, "Content-Type": "application/json"}, body: body && JSON.stringify(body)}); }
  catch { throw new Error("The app is not responding. Is the start window still open?"); }
  const d = await r.json(); if (!r.ok) throw new Error(d.error || "Something went wrong."); return d;
}
export function toast(msg) { const t = h("div", {}, msg); $("#toast").replaceChildren(t); setTimeout(() => t.remove(), 3500); }
export const guard = f => async (...a) => { try { return await f(...a); } catch (e) { toast(e.message); } };

const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
const inline = s => esc(s).split(/(`[^`]+`)/).map(p => p[0] === "`" && p.length > 1 ? `<code>${p.slice(1, -1)}</code>` : p.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>").replace(/\*(\S(?:.*?\S)?)\*/g, "<em>$1</em>")).join("");
export function md(src) {
  let out = "", list = null, para = [];
  const flush = () => { if (para.length) out += `<p>${inline(para.join(" "))}</p>`; para = []; };
  const close = () => { if (list) out += `</${list}>`; list = null; };
  for (const raw of src.split("\n")) {
    const m = raw.match(/^\s*(?:([-])|(\d+)\.)\s+(.*)/);
    if (m) { flush(); const t = m[1] ? "ul" : "ol"; if (list !== t) { close(); out += `<${t}>`; list = t; } out += `<li>${inline(m[3])}</li>`; }
    else if (!raw.trim()) { flush(); close(); }
    else if (list && /^\s{2,}/.test(raw)) out = out.replace(/<\/li>$/, ` ${inline(raw.trim())}</li>`);
    else { close(); para.push(raw.trim()); }
  }
  flush(); close(); return out;
}
export const mdiv = (src, cls = "body") => h("div." + cls, {html: md(src)});

const NS = "http://www.w3.org/2000/svg";
export const svg = (t, a = {}, ...k) => { const e = document.createElementNS(NS, t); for (const [n, v] of Object.entries(a)) e.setAttribute(n, v); e.append(...k); return e; };
const nice = (lo, hi, n = 4) => { const s = (hi - lo) / n || 1, p = 10 ** Math.floor(Math.log10(s)), st = [1, 2, 5, 10].map(x => x * p).find(x => x >= s * .99); const out = []; for (let v = Math.ceil(lo / st) * st; v <= hi + 1e-9; v += st) out.push(+v.toPrecision(10)); return out; };
export const fmt = v => Math.abs(v) >= 1000 ? v.toLocaleString("en", {maximumFractionDigits: 0}) : Math.abs(v) >= 100 ? v.toFixed(0) : +v.toFixed(3) + "";

// Line chart with crosshair. series: Map(name -> [[x, y], ...])
export function lineChart(series, {W = 720, H = 240, label = "Metrics", colors, end, goal} = {}) {
  const names = [...series.keys()], col = n => colors?.[n] || `var(--s${names.indexOf(n) % 6 + 1})`;
  const box = h("div.chart"); if (names.length > 1) box.append(h("div.legend", {}, names.map(n => h("span", {}, h("i", {style: `background:${col(n)}`}), n))));
  const all = [...series.values()].flat(); if (!all.length) return box;
  const L = 46, Rr = 14, T = 10, B = 26; let [x0, x1, y0, y1] = [1 / 0, -1 / 0, 1 / 0, -1 / 0];
  for (const [x, y] of all) if (isFinite(y)) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  if (!isFinite(x0)) return box; if (x1 === x0) x1 = x0 + 1; if (goal) { x1 = goal.at(-1)[0]; y0 = 0; y1 = 11; } else { const pad = (y1 - y0) * .06 || .5; y0 -= pad; y1 += pad; }
  const X = x => L + (x - x0) / (x1 - x0) * (W - L - Rr), Y = y => T + (1 - (y - y0) / (y1 - y0)) * (H - T - B);
  const s = svg("svg", {viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": `${label}: ` + names.map(n => `${n}, last ${fmt(series.get(n).at(-1)[1])}`).join("; ")});
  for (const v of nice(y0, y1)) { s.append(svg("line", {x1: L, x2: W - Rr, y1: Y(v), y2: Y(v), stroke: "var(--line)"})); const t = svg("text", {x: L - 8, y: Y(v) + 4, "text-anchor": "end"}); t.textContent = fmt(v); s.append(t); }
  if (goal) s.append(svg("path", {d: goal.map(([x, y], i) => `${i ? "L" : "M"}${X(x)} ${Y(y)}`).join(""), fill: "none", stroke: "var(--line)", "stroke-width": 3, "stroke-dasharray": "2 9", "stroke-linecap": "round"}));
  else for (const v of nice(x0, x1, 6)) { const t = svg("text", {x: X(v), y: H - 6, "text-anchor": "middle"}); t.textContent = fmt(v); s.append(t); }
  for (const n of names) s.append(svg("path", {d: series.get(n).filter(p => isFinite(p[1])).map(([x, y], i) => `${i ? "L" : "M"}${X(x).toFixed(1)} ${Y(y).toFixed(1)}`).join(""), fill: "none", stroke: col(n), "stroke-width": end ? 3.5 : 2, "stroke-linejoin": "round", "stroke-linecap": "round"}));
  if (end) { const [x, y] = [...series.values()][0].at(-1); s.append(svg("circle", {cx: X(x), cy: Y(y), r: 7, fill: "var(--gold)", stroke: "var(--ink)", "stroke-width": 3})); }
  const hair = svg("line", {y1: T, y2: H - B, stroke: "var(--muted)", visibility: "hidden"}), tip = h("div.tip", {hidden: true}); s.append(hair); box.append(s, tip);
  s.addEventListener("pointermove", e => {
    const r = s.getBoundingClientRect(), mx = (e.clientX - r.left) / r.width * W, xs = all.map(p => p[0]); let bx = xs[0]; for (const x of xs) if (Math.abs(X(x) - mx) < Math.abs(X(bx) - mx)) bx = x;
    hair.setAttribute("x1", X(bx)); hair.setAttribute("x2", X(bx)); hair.setAttribute("visibility", "visible");
    tip.replaceChildren(...names.flatMap(n => { const p = series.get(n).find(p => p[0] === bx); return p ? [h("div", {}, h("b", {}, fmt(p[1])), names.length > 1 ? " " + n : "")] : []; }), h("div", {}, `step ${fmt(bx)}`));
    tip.hidden = false; const px = X(bx) / W * r.width; tip.style.left = (px > r.width * .7 ? px - tip.offsetWidth - 12 : px + 12) + "px"; tip.style.top = s.offsetTop + 8 + "px";
  });
  s.addEventListener("pointerleave", () => { tip.hidden = true; hair.setAttribute("visibility", "hidden"); });
  return box;
}
export function heatmap({title, rows}) {
  const mx = Math.max(...rows.flat().map(Math.abs)) || 1;
  return h("div.heat", {style: "display:block"}, title && h("p.small", {}, title), h("div.heat", {role: "img", "aria-label": title || "Heatmap", style: `grid-template-columns:repeat(${rows[0].length},minmax(4px,20px))`},
    rows.flatMap((r, i) => r.map((v, j) => h("i", {title: `[${i}, ${j}] ${v}`, style: `background:color-mix(in oklch, var(${v < 0 ? "--s2" : "--s1"}) ${Math.round(Math.abs(v) / mx * 100)}%, var(--sunk))`})))));
}
