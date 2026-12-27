"""Keeps one worker warm so a run starts instantly instead of waiting for `import torch`."""
import json, os, subprocess, sys, threading, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAX_EVENTS = 8000


class Worker:
    def __init__(self):
        kw = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {"start_new_session": True}
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONPATH=ROOT)
        self.p = subprocess.Popen([sys.executable, "-u", "-m", "descent.worker"], cwd=ROOT, env=env, text=True,
                                  encoding="utf-8", errors="replace", stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, bufsize=1, **kw)

    def kill(self):
        if self.p.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.p.pid)], capture_output=True,
                               creationflags=subprocess.CREATE_NO_WINDOW)
            else:
                import signal
                try: os.killpg(self.p.pid, signal.SIGKILL)
                except ProcessLookupError: pass


class Job:
    def __init__(self, payload, timeout, on_done=None):
        self.id, self.payload, self.timeout, self.on_done = uuid.uuid4().hex, payload, timeout, on_done
        self.events, self.finished, self.ok, self.result = [], False, False, {}
        self.outcome = None
        self.worker, self.stopped, self.cond = None, False, threading.Condition()

    def add(self, ev):
        with self.cond:
            if len(self.events) < MAX_EVENTS or ev["t"] in ("done", "test", "error"):
                self.events.append(ev)
            self.cond.notify_all()

    def finish(self, ev):
        if self.finished: return
        self.ok, self.result = ev.get("ok", False), ev.get("result", {})
        if self.on_done and not self.stopped:
            try: self.outcome = self.on_done(self)
            except Exception as e: self.outcome = {"error": repr(e)}
        ev["outcome"] = self.outcome
        self.add(ev)
        with self.cond:
            self.finished = True
            self.cond.notify_all()

    def wait_events(self, since, wait=10):
        with self.cond:
            if len(self.events) <= since and not self.finished:
                self.cond.wait(wait)
            return self.events[since:], self.finished


class Runner:
    def __init__(self):
        self.lock, self.jobs, self.info = threading.Lock(), {}, {}
        self.current, self.closed = None, False
        self.warm = Worker()

    def submit(self, payload, timeout=60, on_done=None):
        job = Job(payload, timeout, on_done)
        with self.lock:
            if self.current and not self.current.finished:
                self._stop(self.current, "Replaced by a new run.")
            w = self.warm if self.warm.p.poll() is None else Worker()
            job.worker, self.current = w, job
            self.jobs[job.id] = job
            for k in list(self.jobs)[:-20]: del self.jobs[k]
            self.warm = Worker()
        threading.Thread(target=self._pump, args=(job,), daemon=True).start()
        return job

    def _pump(self, job):
        p = job.worker.p
        try:
            p.stdin.write(json.dumps(job.payload) + "\n"); p.stdin.flush()
        except OSError:
            pass
        timer = None
        for line in p.stdout:
            try: ev = json.loads(line)
            except ValueError: ev = {"t": "err", "s": line}
            if not isinstance(ev, dict) or "t" not in ev: ev = {"t": "out", "s": line}
            if ev["t"] == "ready":
                self.info = {k: ev[k] for k in ("torch", "device", "gpu")}
                timer = threading.Timer(job.timeout, self._stop, (job, f"Time limit reached ({job.timeout}s). Is there an endless loop, or too much work?"))
                timer.daemon = True; timer.start()
                continue
            if ev["t"] == "done":
                job.finish(ev); break
            job.add(ev)
        if timer: timer.cancel()
        if not job.finished:
            job.add({"t": "error", "s": "The run ended unexpectedly (crash or out of memory)."})
            job.finish({"t": "done", "ok": False, "tested": False, "result": {}, "secs": 0})
        job.worker.kill()

    def _stop(self, job, why):
        if job.finished: return
        job.stopped = True
        job.add({"t": "error", "s": why})
        job.finish({"t": "done", "ok": False, "tested": False, "result": {}, "secs": 0, "stopped": True})
        job.worker.kill()

    def stop(self, jid):
        if jid in self.jobs: self._stop(self.jobs[jid], "Stopped.")

    def run_sync(self, payload, timeout):
        job = self.submit(payload, timeout)
        with job.cond:
            while not job.finished: job.cond.wait(1)
        return job

    def close(self):
        self.closed = True
        self.warm.kill()
        if self.current: self.current.worker.kill()
