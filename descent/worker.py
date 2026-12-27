"""One warm process per run. Reads a single JSON job from stdin, streams JSON events, exits."""
import ast, inspect, io, json, sys, time, traceback, types

_real = sys.stdout
_real.reconfigure(encoding="utf-8")
sys.stdin.reconfigure(encoding="utf-8")


def emit(ev):
    _real.write(json.dumps(ev) + "\n")
    _real.flush()


class Out(io.TextIOBase):
    def __init__(self, kind): self.kind = kind
    def writable(self): return True
    def write(self, s):
        if s: emit({"t": self.kind, "s": s[:20000]})
        return len(s)


import math, random
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
import warnings
warnings.filterwarnings('ignore', message='Failed to preload')
import torch._dynamo          # optimisers import this lazily (seconds); pay for it while idle
from descent import labkit


def seed(s=0):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def base_ns():
    ns = {"__name__": "__main__", "torch": torch, "nn": nn, "F": F, "math": math, "np": np}
    ns.update({n: getattr(labkit, n) for n in labkit.NAMES})
    return ns


def nice_tb(e):
    if isinstance(e, SyntaxError):
        return f"Line {e.lineno}: {e.msg}\n    {(e.text or '').rstrip()}"
    frames = [f for f in traceback.extract_tb(e.__traceback__) if f.filename == "your_code.py"]
    where = "".join(f"  line {f.lineno}, in {f.name}\n" for f in frames[-6:])
    return f"{where}{type(e).__name__}: {e}"


class Sol:
    """What the tests see: the learner's names, with a friendly error for missing ones."""
    def __init__(self, ns): self.__dict__["_ns"] = ns
    def __getattr__(self, k):
        if k not in self._ns:
            raise AssertionError(f"`{k}` is not defined in your code yet.")
        return self._ns[k]


def close(a, b, msg="", tol=1e-4):
    a, b = torch.as_tensor(a).detach().float().cpu(), torch.as_tensor(b).detach().float().cpu()
    assert a.shape == b.shape, f"{msg + ': ' if msg else ''}expected shape {tuple(b.shape)}, got {tuple(a.shape)}"
    if a.numel():
        assert not torch.isnan(a).any(), f"{msg + ': ' if msg else ''}result contains NaN"
        d = (a - b).abs().max().item()
        assert d <= tol, f"{msg + ': ' if msg else ''}values are off by up to {d:.4g}"


def check_forbidden(tree, names):
    used = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    used |= {a.name.split(".")[-1] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    return sorted(used & set(names))


def run_tests(ns, tests, sd):
    tns = base_ns()
    tns.update(sol=Sol(ns), close=close, SEED=sd, seed=seed, SOURCE=ns.get("__source__", ""), RESULT={},
               labkit_Data=labkit.Data, labkit_hidden=labkit.hidden_loss)
    exec(compile(tests, "tests.py", "exec"), tns)
    ok_all = True
    for name, fn in [(k, v) for k, v in list(tns.items()) if k.startswith("test_") and callable(v)]:
        stretch = name.startswith("test_stretch")
        seed(sd)
        t = time.time()
        try:
            note = fn()
            ok, msg = True, note if isinstance(note, str) else ""
        except AssertionError as e:
            ok, msg = False, str(e) or "assertion failed"
        except Exception as e:
            ok, msg = False, nice_tb(e)
        ok_all &= ok or stretch
        emit({"t": "test", "name": name, "label": inspect.getdoc(fn) or name, "ok": ok, "msg": msg[:1500],
              "stretch": stretch, "secs": round(time.time() - t, 2)})
    return ok_all, tns["RESULT"]


def main():
    emit({"t": "ready", "torch": torch.__version__, "device": labkit.DEVICE,
          "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None})
    line = sys.stdin.readline()
    if not line.strip():
        return
    job = json.loads(line)
    labkit._emit = emit
    sys.stdout, sys.stderr = Out("out"), Out("err")
    warnings.formatwarning = lambda m, c, f, l, line=None: f"{c.__name__}: {m}\n"
    code, tests, sd = job["code"], job.get("tests"), job.get("seed", 0)
    ok, result, ran = True, {}, False
    t0 = time.time()
    try:
        tree = ast.parse(code, "your_code.py")
        bad = check_forbidden(tree, job.get("forbid", []))
        if bad and tests:
            emit({"t": "test", "name": "forbid", "label": "Built from scratch", "ok": False, "stretch": False,
                  "msg": "Not allowed here: " + ", ".join(bad) + ". The point is to build it yourself."})
            ok, ran = False, True
        else:
            ns = base_ns()
            ns["__source__"] = code
            seed(sd)
            body, last = tree.body, None
            if not tests and body and isinstance(body[-1], ast.Expr):
                last = ast.Expression(body.pop().value)
            exec(compile(tree, "your_code.py", "exec"), ns)
            if last is not None:
                v = eval(compile(last, "your_code.py", "eval"), ns)
                if v is not None: print(repr(v))
            if tests:
                ran = True
                ok, result = run_tests(ns, tests, sd)
    except SystemExit:
        ok = not tests
    except BaseException as e:
        ok = False
        emit({"t": "error", "s": nice_tb(e)})
    emit({"t": "done", "ok": ok, "tested": ran, "result": result, "secs": round(time.time() - t0, 2)})


if __name__ == "__main__":
    main()
