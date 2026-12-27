// Bundled into web/vendor/editor.js:
//   npm i codemirror @codemirror/lang-python @lezer/highlight esbuild
//   npx esbuild editor.src.js --bundle --format=esm --minify --outfile=editor.js
import {EditorView, basicSetup} from "codemirror";
import {keymap, ViewPlugin, Decoration} from "@codemirror/view";
import {Prec} from "@codemirror/state";
import {indentWithTab} from "@codemirror/commands";
import {python, pythonLanguage} from "@codemirror/lang-python";
import {indentUnit, syntaxTree, syntaxHighlighting, HighlightStyle} from "@codemirror/language";
import {tags as t, tagHighlighter, highlightTree} from "@lezer/highlight";

const base = tagHighlighter([
  {tag: [t.keyword, t.operatorKeyword, t.controlKeyword, t.definitionKeyword, t.moduleKeyword, t.modifier], class: "k-key"},
  {tag: [t.string, t.special(t.string)], class: "k-str"},
  {tag: [t.number, t.bool, t.null], class: "k-num"},
  {tag: [t.comment, t.lineComment], class: "k-com"},
  {tag: [t.operator, t.arithmeticOperator, t.compareOperator, t.logicOperator, t.bitwiseOperator, t.definitionOperator, t.updateOperator, t.derefOperator], class: "k-op"},
  {tag: [t.function(t.variableName), t.function(t.propertyName), t.function(t.definition(t.variableName))], class: "k-fn"},
  {tag: [t.definition(t.className), t.className], class: "k-cls"},
  {tag: [t.meta], class: "k-cls"},
]);
const MODULES = new Set("torch nn F math np random json re time datasets transformers itertools collections optim".split(" "));
const BUILTINS = new Set("print len range sum min max abs sorted enumerate zip map filter list dict set tuple int float str bool isinstance super round open type any all next iter reversed track show".split(" "));
const SHAPE = /\((?:[A-Z]\w{0,2}|\d+)(?:\s*[,·×]\s*(?:[A-Z]\w{0,2}|\d+|…|\.\.\.))*,?\)/g;

// One classifier for the editor and for static snippets. Returns sorted [from, to, class].
function ranges(tree, read, from, to) {
  const out = new Map();
  highlightTree(tree, base, (a, b, c) => out.set(a, [a, b, c]), from, to);
  tree.iterate({from, to, enter: n => {
    if (n.name === "Comment") {
      const s = read(n.from, n.to); let at = n.from; const parts = [];
      for (const m of s.matchAll(SHAPE)) { const a = n.from + m.index; if (a > at) parts.push([at, a, "k-com"]); parts.push([a, a + m[0].length, "k-shape"]); at = a + m[0].length; }
      if (parts.length) { if (at < n.to) parts.push([at, n.to, "k-com"]); out.delete(n.from); for (const p of parts) out.set(p[0], p); }
    } else if (n.name === "VariableName") {
      const s = read(n.from, n.to), up = n.node.parent?.name, set = c => out.set(n.from, [n.from, n.to, c]);
      if (s === "self") set("k-self");
      else if (up === "ParamList") set("k-arg");
      else if (up === "ArgList" && n.node.nextSibling?.name === "AssignOp") set("k-arg");
      else if (MODULES.has(s)) set("k-mod");
      else if (up === "CallExpression" && /^[A-Z][a-z]/.test(s)) set("k-cls");
      else if (up === "CallExpression" && BUILTINS.has(s)) set("k-mod");
    } else if (n.name === "PropertyName" && /^[A-Z][a-z]/.test(read(n.from, n.to))) out.set(n.from, [n.from, n.to, "k-cls"]);
  }});
  return [...out.values()].filter(r => r[1] > r[0]).sort((a, b) => a[0] - b[0]);
}
const marks = {}, mark = c => marks[c] ??= Decoration.mark({class: c});
const build = v => Decoration.set(v.visibleRanges.flatMap(({from, to}) => ranges(syntaxTree(v.state), (a, b) => v.state.sliceDoc(a, b), from, to)).map(([a, b, c]) => mark(c).range(a, b)), true);
const colours = ViewPlugin.fromClass(class {
  constructor(v) { this.decorations = build(v); }
  update(u) { if (u.docChanged || u.viewportChanged || syntaxTree(u.startState) !== syntaxTree(u.state)) this.decorations = build(u.view); }
}, {decorations: p => p.decorations});

// Static, coloured snippet as a DocumentFragment.
export function highlight(code) {
  const f = document.createDocumentFragment(); let at = 0;
  for (const [a, b, c] of ranges(pythonLanguage.parser.parse(code), (x, y) => code.slice(x, y), 0, code.length)) {
    if (a < at) continue;
    if (a > at) f.append(code.slice(at, a));
    const s = document.createElement("span"); s.className = c; s.textContent = code.slice(a, b); f.append(s); at = b;
  }
  f.append(code.slice(at)); return f;
}
export function createEditor(parent, doc, {onRun, onSubmit, onChange, label}) {
  const view = new EditorView({parent, doc, extensions: [
    Prec.highest(keymap.of([
      {key: "Mod-Enter", run: () => (onRun?.(), true)},
      {key: "Mod-Shift-Enter", run: () => (onSubmit?.(), true)},
    ])),
    basicSetup, keymap.of([indentWithTab]), python(), indentUnit.of("    "), colours,
    syntaxHighlighting(HighlightStyle.define([{tag: t.invalid, class: ""}])),   // switches CodeMirror's default colours off
    EditorView.theme({}, {dark: true}),
    EditorView.contentAttributes.of({"aria-label": label || "Python code"}),
    EditorView.updateListener.of(u => u.docChanged && onChange?.(u.state.doc.toString())),
  ]});
  return {get: () => view.state.doc.toString(), set: s => view.dispatch({changes: {from: 0, to: view.state.doc.length, insert: s}}), focus: () => view.focus(), destroy: () => view.destroy()};
}
