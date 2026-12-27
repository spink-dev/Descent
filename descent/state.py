"""Progress on disk (data/progress.json) and everything derived from it."""
import json, math, os, threading, time
from datetime import date
from . import content
from .dsl import QUESTS, STEPS, WORLDS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DESCENT_DATA") or os.path.join(ROOT, "data")
TOTAL_XP = sum(s["xp"] + (20 if "test_stretch" in s.get("tests", "") else 0) for s in STEPS.values())
DAY = 86400
BOXES = [1, 3, 7, 21, 60]            # days until a remembered question comes back
HINT_COST = 10
RANKS = [(0, "Random init"), (.04, "Bigram"), (.12, "Perceptron"), (.24, "Attention head"), (.38, "Transformer"),
         (.52, "Base model"), (.66, "Instruct model"), (.80, "Reasoner"), (.93, "Frontier model")]


class Store:
    def __init__(self):
        os.makedirs(DATA, exist_ok=True)
        self.path, self.lock = os.path.join(DATA, "progress.json"), threading.RLock()
        self.d = {"steps": {}, "drafts": {}, "reviews": {}, "days": [], "thoughts": [], "log": [], "exam": {}, "surprises": 0, "predictions": 0}
        if os.path.exists(self.path):
            try:
                with open(self.path, encoding="utf-8") as f: self.d.update(json.load(f))
            except ValueError:                     # keep the damaged file instead of overwriting it
                os.replace(self.path, f"{self.path}.broken-{int(time.time())}")

    def save(self):
        with self.lock:
            tmp = self.path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f: json.dump(self.d, f, ensure_ascii=False, indent=1)
            for i in range(10):                    # Windows: a virus scanner may briefly hold the file
                try: os.replace(tmp, self.path); return
                except PermissionError: time.sleep(.05)
            os.replace(tmp, self.path)

    def step(self, sid):
        return self.d["steps"].setdefault(sid, {"done": False, "xp": 0, "hints": 0, "attempts": 0, "stretch": False})

    def award(self, sid, xp):
        s, gain = self.step(sid), 0
        if xp > s["xp"]:
            gain, s["xp"] = xp - s["xp"], xp
        if not s["done"]:
            s["done"], s["at"] = True, int(time.time())
        today = date.today().isoformat()
        if today not in self.d["days"]: self.d["days"].append(today)
        if gain: self.d["log"].append([int(time.time()), self.loss()])
        self.save()
        return gain

    def xp(self): return sum(s["xp"] for s in self.d["steps"].values())
    def frac(self): return min(1, self.xp() / TOTAL_XP)

    def loss(self):
        """Your loss: starts at ln(50257), the loss of a model that knows nothing about GPT-2's vocabulary."""
        return round(0.8 + (math.log(50257) - 0.8) * math.exp(-3.2 * self.frac()), 3)

    def rank(self):
        f, i = self.frac(), 0
        for j, (t, _) in enumerate(RANKS):
            if f >= t: i = j
        return {"name": RANKS[i][1], "index": i, "next": RANKS[i + 1][1] if i + 1 < len(RANKS) else None,
                "to_next": max(0, math.ceil((RANKS[i + 1][0] - f) * TOTAL_XP)) if i + 1 < len(RANKS) else 0}

    def boss_beaten(self, slug):
        return any(self.d["steps"].get(s["id"], {}).get("done") for w in WORLDS if w["slug"] == slug
                   for q in w["quests"] if q["boss"] for s in q["steps"])

    def quest_done(self, qid): return all(self.d["steps"].get(s["id"], {}).get("done") for s in QUESTS[qid]["steps"])
    def exam_open(self): return all(self.boss_beaten(w["slug"]) for w in WORLDS if not w.get("optional"))

    # --- spaced repetition
    def remember(self, sid, ok):
        r = self.d["reviews"].get(sid)
        box = (min(r["box"] + 1, len(BOXES) - 1) if ok else 0) if r else 0
        self.d["reviews"][sid] = {"box": box, "due": int(time.time() + BOXES[box] * DAY)}

    def due(self):
        now = time.time()
        return sorted((s for s, r in self.d["reviews"].items() if r["due"] <= now and s in STEPS), key=lambda s: self.d["reviews"][s]["due"])
