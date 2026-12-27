from ..dsl import *

world("evaluation", "Evaluation", "Know whether it got better, or whether you just got lucky.", "Evaluation and statistics", [
quest("mcq", "How models take exams", 14, [
    card("No pen, only probabilities", """
        Multiple choice for a language model: append each option to the question and measure how likely the model finds it. The highest log-probability wins.

        Trap: longer answers have more tokens, and so automatically a lower sum."""),
    code("Score the options", """
        Write `pick(logp_tokens, lengths, prior=None)` → (B,) index of the chosen option.

        - `logp_tokens`: (B, C, T) log-prob per answer token, right-padded with arbitrary numbers
        - `lengths`: (B, C) true number of tokens
        - score = mean log-prob over the real tokens
        - if `prior` (B, C) is given (the same mean log-prob *without* the question), subtract it""",
        """
        def pick(logp_tokens, lengths, prior=None):
            ...
        """,
        """
        def test_mean():
            "Length does not decide"
            l = torch.tensor([[[-1., -1., -1., -1.], [-1.5, 0, 0, 0]]]); assert sol.pick(l, torch.tensor([[4, 1]])).tolist() == [0]
        def test_padding():
            "Padding is ignored, even if it contains nonsense"
            l = torch.tensor([[[-2., 99., float('nan')], [-1., -1., -1.]]]); assert sol.pick(l, torch.tensor([[1, 3]])).tolist() == [1]
        def test_prior():
            "An option that is always likely loses its advantage"
            l = torch.tensor([[[-1.], [-1.2]]]); n = torch.ones(1, 2).long(); assert sol.pick(l, n).tolist() == [0]; assert sol.pick(l, n, torch.tensor([[-1., -3.]])).tolist() == [1]
        def test_batch():
            "Batched"
            l = torch.randn(50, 4, 6) - 2; n = torch.randint(1, 7, (50, 4)); w = [max(range(4), key=lambda c: l[b, c, :n[b, c]].mean().item()) for b in range(50)]; assert sol.pick(l, n).tolist() == w
        """,
        """
        def pick(logp_tokens, lengths, prior=None):
            T = logp_tokens.shape[-1]
            real = torch.arange(T, device=lengths.device) < lengths[..., None]
            score = torch.where(real, logp_tokens, 0).sum(-1) / lengths
            if prior is not None:
                score = score - prior
            return score.argmax(-1)
        """, ["Build a mask by comparing `arange(T)` with the lengths.", "`nan * 0` is still nan. `torch.where` avoids that."]),
]),
quest("noise", "Error bars or it didn't happen", 18, [
    number("A model gets 80 % on a benchmark of 400 questions. What is the standard error, in percentage points?", 2.0, "√(0.8 · 0.2 / 400) = 0.02. The 95 % interval is about 76 % to 84 %. An 'improvement' to 82 % proves nothing.", unit="points"),
    lab("Leaderboard of clones", "20 **identical** models (true accuracy 70 %) take a benchmark with 200 questions.",
        "How far apart are the best and the worst?", ["Under 1 point", "About 3 points", "More than 8 points"], 2,
        "Pure luck spreads them by 10 points or more. Pick the winner of 20 runs and you mostly pick luck.",
        """
        for n in [200, 2000, 20000]:
            acc = (torch.rand(20, n) < 0.70).float().mean(1) * 100
            print(f"{n:6d} questions   worst {acc.min():.1f}   best {acc.max():.1f}   spread {acc.max() - acc.min():.1f} points")
        """),
    code("Paired bootstrap", """
        Two models, the **same** questions. Write `compare(a, b, n_boot=5000, seed=0)`:

        - `a`, `b`: (N,) tensors with 0/1 per question
        - return `(diff, low, high)` as floats: mean(a) − mean(b) and the 95 % percentile interval
        - resample **questions**, so that pairs stay together""",
        """
        def compare(a, b, n_boot=5000, seed=0):
            ...
            return diff, low, high
        """,
        """
        def test_diff():
            "The difference is right"
            a, b = (torch.rand(300) < .8).float(), (torch.rand(300) < .6).float(); d, l, h = sol.compare(a, b); close(d, (a - b).mean(), tol=1e-5); assert l < d < h
        def test_paired():
            "Uses the pairing: correlated models give a narrow interval"
            a = (torch.rand(1000) < .5).float(); b = a.clone(); b[:20] = 0; a[:20] = 1; d, l, h = sol.compare(a, b); close(d, .02, tol=1e-4); assert h - l < .025, f"width {h-l:.3f}. Independent resampling would be about 0.09"; assert l > 0
        def test_width():
            "The interval has the right width"
            a, b = (torch.rand(2000) < .7).float(), (torch.rand(2000) < .7).float(); d, l, h = sol.compare(a, b); se = (a - b).std().item() / math.sqrt(2000); close((h - l) / (2 * 1.96 * se), 1., tol=.08)
        def test_seed():
            "Reproducible"
            a, b = (torch.rand(100) < .7).float(), (torch.rand(100) < .5).float(); assert sol.compare(a, b, seed=3) == sol.compare(a, b, seed=3)
        """,
        """
        def compare(a, b, n_boot=5000, seed=0):
            d = (a.double() - b.double())
            g = torch.Generator().manual_seed(seed)
            idx = torch.randint(len(d), (n_boot, len(d)), generator=g)
            means = d[idx].mean(1)
            low, high = torch.quantile(means, torch.tensor([0.025, 0.975], dtype=torch.double)).tolist()
            return d.mean().item(), low, high
        """, ["If questions stay paired, you only need the difference per question.", "(n_boot, N) random indices, mean over dim 1, then two quantiles."]),
]),
quest("leaks", "Did it see the exam?", 14, [
    card("Contamination", """
        Benchmarks end up on the web, the web ends up in the training data. Then you measure memory and call it intelligence.

        Standard check: does a long word n-gram from the test question appear in the training text? Popular choices are 8 to 13 words."""),
    code("Contamination detector", """
        Write `contaminated(test_items, train_docs, n=8)` → list of bools, one per test item.

        - normalise: lowercase, every non-alphanumeric character becomes a space
        - True if any word n-gram of the item appears in any training doc
        - items shorter than n words: the whole item must appear as consecutive words
        - must be fast for 2,000 items and 2,000 docs""",
        """
        def contaminated(test_items, train_docs, n=8):
            ...
        """,
        """
        def test_basic():
            "Finds a hidden copy, ignores similar topics"
            q = "What is the capital city of the Swiss canton of Uri today"; assert sol.contaminated([q, "Name the biggest lake that lies entirely inside of Switzerland"], ["foo " + q + " bar", "lakes in switzerland are big"]) == [True, False]
        def test_norm():
            "Case and punctuation do not hide a leak"
            assert sol.contaminated(["If x=3, what is x-squared plus two-thirds of y?"], ["Q: IF X = 3 what is x squared, plus two thirds of Y"]) == [True]
        def test_short():
            "Short items: whole words only"
            assert sol.contaminated(["two plus two", "cat"], ["what is two plus two then", "concatenate"]) == [True, False]
        def test_fast():
            "2,000 × 2,000 in under 4 seconds"
            import time, random; W = [f"w{i}" for i in range(5000)]; mk = lambda k: " ".join(random.choices(W, k=k)); T = [mk(30) for _ in range(2000)]; D = [mk(200) for _ in range(2000)]; D[7] += " " + T[5]
            t = time.time(); r = sol.contaminated(T, D); assert time.time() - t < 4, "too slow: do not compare every item with every doc"; assert r[5] and sum(r) == 1
        """,
        """
        import re

        def contaminated(test_items, train_docs, n=8):
            words = lambda s: re.sub(r"[^a-z0-9]+", " ", s.lower()).split()
            items = [words(t) for t in test_items]
            want = {}                                         # n-gram -> items that contain it
            for i, w in enumerate(items):
                k = min(n, len(w))
                for j in range(len(w) - k + 1):
                    want.setdefault(tuple(w[j:j + k]), set()).add(i)
            sizes = {len(g) for g in want if g}
            hit = set()
            for doc in train_docs:
                w = words(doc)
                for k in sizes:
                    for g in zip(*(w[j:] for j in range(k))):
                        if g in want:
                            hit |= want[g]
            return [i in hit for i in range(len(items))]
        """, ["Put the n-grams of one side into a set or dict. Then scan the other side once.", "Items of different lengths need different n-gram sizes. How many distinct sizes are there at most?"]),
]),
quest("calibration", "Knowing what you know", 14, [
    choice("A model says '90 % sure' on 100 answers and 60 are correct. It is…", ["well calibrated", "underconfident", "overconfident", "inaccurate, but calibrated"], 2, "Calibrated means: of all statements made with 90 %, about 90 % are true."),
    code("Expected calibration error", """
        Write `ece(conf, correct, bins=10)` → float.

        - `conf`: (N,) in [0, 1], `correct`: (N,) of 0/1
        - equal-width bins; confidence 1.0 belongs to the last bin
        - ECE = Σ (share of samples in the bin) · |accuracy − mean confidence|
        - empty bins do not count""",
        """
        def ece(conf, correct, bins=10):
            ...
        """,
        """
        def test_value():
            "The value is right on a tiny example"
            close(sol.ece(torch.tensor([.95, .95, .95, .95, .35, .35]), torch.tensor([1., 1., 0., 1., 0., 1.])), 4/6 * .2 + 2/6 * .15)
        def test_perfect():
            "Close to 0 for calibrated predictions"
            c = torch.rand(100000); assert sol.ece(c, (torch.rand(100000) < c).float()) < .01
        def test_edges():
            "Confidences of exactly 0 and 1 work"
            close(sol.ece(torch.tensor([0., 1.]), torch.tensor([0., 1.])), 0.)
        def test_stretch_temperature():
            "Bonus: fit_temperature(logits, y) finds the T that repairs overconfident logits"
            l = torch.randn(5000, 5) * 2; y = torch.multinomial(l.softmax(1), 1)[:, 0]; T = float(sol.fit_temperature(l * 3, y)); assert abs(T - 3) < .25, f"T = {T:.2f}, should be about 3"
        """,
        """
        def ece(conf, correct, bins=10):
            b = (conf * bins).long().clamp(max=bins - 1)
            n = torch.bincount(b, minlength=bins).float()
            c = torch.zeros(bins).index_add_(0, b, conf.float())
            a = torch.zeros(bins).index_add_(0, b, correct.float())
            return ((a - c).abs().sum() / n.sum()).item()     # (n/N)·|a/n - c/n| = |a - c| / N

        def fit_temperature(logits, y):
            t = torch.zeros((), requires_grad=True)
            opt = torch.optim.Adam([t], lr=0.05)
            for _ in range(300):
                loss = F.cross_entropy(logits / t.exp(), y)
                opt.zero_grad(); loss.backward(); opt.step()
            return t.exp().item()
        """, ["Turn a confidence into a bin number with one multiplication and a clamp.", "Per bin you need three things: count, sum of confidences, sum of hits."]),
]),
quest("judge", "The biased judge", 14, [
    lab("LLM as judge", "A simulated judge compares answers of two **equally good** models. Like many real judges, it has a soft spot for whatever is shown first.",
        "Model A is always shown first. What win rate will A get?", ["About 50 %", "Clearly over 50 %", "Clearly under 50 %"], 1,
        "Position bias looks exactly like quality. Judges also tend to prefer long answers and their own style. Swap positions, control the length, and check against human ratings.",
        """
        quality_a, quality_b = torch.randn(5000), torch.randn(5000)
        def judge(first, second, bias=0.8):                    # True if the first one wins
            return torch.rand(len(first)) < torch.sigmoid(1.5 * (first - second) + bias)
        print(f"A always first:   A wins {judge(quality_a, quality_b).float().mean():.1%}")
        print(f"A always second:  A wins {(~judge(quality_b, quality_a)).float().mean():.1%}")
        """),
    code("A fair verdict", """
        Write `fair_winrate(judge, A, B)` → `(winrate, consistency)`, floats.

        - `judge(x, y)` → True if the answer shown **first** wins. Call it in both orders for every pair
        - A wins both: 1 point. B wins both: 0. Contradiction: 0.5
        - `winrate`: average points of A. `consistency`: share of pairs without contradiction""",
        """
        def fair_winrate(judge, A, B):
            ...
        """,
        """
        def test_position_only():
            "A judge who always picks the first: 0.5, with consistency 0"
            assert tuple(sol.fair_winrate(lambda x, y: True, [1, 2, 3], [4, 5, 6])) == (.5, 0.)
        def test_honest():
            "An honest judge"
            w, c = sol.fair_winrate(lambda x, y: x > y, [5, 1, 9, 7], [2, 3, 4, 5]); close(w, .75); close(c, 1.)
        def test_mixed():
            "A mix of clear and contradictory cases"
            w, c = sol.fair_winrate(lambda x, y: x + 2 > y, [5, 1, 9, 0], [4, 2, 1, 9]); close(w, (.5 + .5 + 1 + 0) / 4); close(c, .5)
        """,
        """
        def fair_winrate(judge, A, B):
            points, clear = 0.0, 0
            for a, b in zip(A, B):
                w1, w2 = bool(judge(a, b)), not judge(b, a)     # does A win in each order?
                points += (w1 + w2) / 2
                clear += w1 == w2
            return points / len(A), clear / len(A)
        """, ["In the second call A is in second place. When has A won there?"]),
]),
quest("agree", "Do your labellers agree?", 12, [
    number("Two people label 100 answers. They agree on 90. Both say *good* 90 % of the time. What is Cohen's κ?", 0.444, "By chance they already agree 0.9² + 0.1² = 0.82. κ = (0.90 − 0.82) / (1 − 0.82) = 0.44. Not impressive at all.", .02),
    code("Curate by agreement", """
        Write two functions:

        - `kappa(a, b)`: two equally long lists of labels. κ = (agreement − chance) / (1 − chance). Chance = Σ over labels of the two people's label shares multiplied. If chance is 1, return 1.0
        - `curate(votes, need)`: `votes` is a list of lists (one per item). Return `[(index, label)]` for items where one label holds **at least** the share `need` of the votes and is the sole winner""",
        """
        def kappa(a, b):
            ...

        def curate(votes, need):
            ...
        """,
        """
        def test_kappa():
            "Kappa on known cases"
            k = sol.kappa(["g"] * 85 + ["g"] * 5 + ["b"] * 5 + ["b"] * 5, ["g"] * 85 + ["b"] * 5 + ["g"] * 5 + ["b"] * 5); assert abs(k - .4444) < 1e-3, k; assert abs(sol.kappa([1, 1, 2, 2], [2, 2, 1, 1]) + 1) < 1e-9; assert sol.kappa(["x"] * 3, ["x"] * 3) == 1
        def test_curate():
            "Keeps clear items, drops ties and weak majorities"
            r = [tuple(x) for x in sol.curate([["a", "a", "b"], ["a", "b"], ["c"], ["a", "b", "c"], []], .5)]; assert r == [(0, "a"), (2, "c")], r
        """,
        """
        from collections import Counter

        def kappa(a, b):
            n = len(a)
            same = sum(x == y for x, y in zip(a, b)) / n
            ca, cb = Counter(a), Counter(b)
            chance = sum(ca[l] * cb[l] for l in ca) / n ** 2
            return 1.0 if chance == 1 else (same - chance) / (1 - chance)

        def curate(votes, need):
            kept = []
            for i, v in enumerate(votes):
                top = Counter(v).most_common(2)
                if top and top[0][1] / len(v) >= need and (len(top) == 1 or top[0][1] > top[1][1]):
                    kept.append((i, top[0][0]))
            return kept
        """, ["`Counter` counts labels. A missing label counts as 0.", "`most_common(2)` shows a tie at a glance."]),
    choice("κ between your labellers is 0.3. What do you do first?", ["Hire more labellers and average", "Rewrite the guideline with examples of the disputed cases", "Drop every disputed item", "Let an LLM decide"], 1,
        "Low agreement usually means the question is unclear. More votes on an unclear question give a precise answer to nothing."),
]),
quest("boss", "Boss: The audit", 30, [
    code("Is A really better?", """
        A lab claims a win. You get the raw data of 60 such claims and must judge each one.

        Write `audit(items, train_docs)` → `"A"`, `"B"` or `"inconclusive"`.

        - `items`: list of dicts `{"q": text, "a": 0/1, "b": 0/1}`, both models on the same questions
        - `train_docs`: texts that at least one of the models was trained on
        - the data has the problems of real benchmarks. Look closely before you calculate
        - claim a winner only at 95 % confidence. At least **90 %** of verdicts must be right""",
        """
        def audit(items, train_docs):
            ...
        """,
        """
        def _case(rng, kind):
            W = [f"term{i}" for i in range(3000)]; mk = lambda: " ".join(rng.choices(W, k=14)) + "?"
            pa, pb = {"A": (.75, .55), "B": (.55, .75), "tie": (.65, .65)}[kind]; it = [{"q": mk(), "a": int(rng.random() < pa), "b": int(rng.random() < pb)} for _ in range(450)]
            docs = [" ".join(rng.choices(W, k=60)) for _ in range(40)]; other = rng.choice("ab"); 
            for _ in range(250):
                q = mk(); r = {"q": q, "a": int(rng.random() < pa), "b": int(rng.random() < pb)}; r[other] = 1; r["b" if other == "a" else "a"] = int(rng.random() < .45); it.append(r); docs.append(" ".join(rng.choices(W, k=10)) + " " + q.upper().replace("?", " !") + " " + rng.choice(W))
            fav = rng.choice("ab")
            for _ in range(3):
                q = mk(); r = {"q": q, "a": int(fav == "a"), "b": int(fav == "b")}; it += [{**r, "q": rng.choice([q, q.capitalize(), "  " + q])} for _ in range(40)]
            rng.shuffle(it); return it, docs, {"A": "A", "B": "B", "tie": "inconclusive"}[kind]
        def test_boss():
            "At least 54 of 60 verdicts are right"
            import random; rng = random.Random(SEED + 99); ok, conf = 0, {}
            for i in range(60):
                it, docs, want = _case(rng, ("A", "B", "tie")[i % 3]); got = sol.audit([dict(x) for x in it], list(docs)); ok += got == want; conf[(want, got)] = conf.get((want, got), 0) + 1
            wrong = ", ".join(f"{n}x truth {w} but you said {g}" for (w, g), n in conf.items() if w != g); RESULT["right"] = ok; assert ok >= 54, f"{ok}/60 right. {wrong}"; return f"{ok}/60 right"
        """,
        """
        import re

        def audit(items, train_docs):
            norm = lambda s: " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())
            train = [norm(d) for d in train_docs]
            grams = set()
            for d in train:
                w = d.split()
                grams.update(tuple(w[i:i + 8]) for i in range(len(w) - 7))
            clean = {}
            for it in items:
                q = norm(it["q"])
                w = q.split()
                leaked = any(tuple(w[i:i + 8]) in grams for i in range(len(w) - 7))
                if not leaked:
                    clean.setdefault(q, it["a"] - it["b"])      # every question counts once
            d = torch.tensor(list(clean.values())).float()
            z = d.mean() / (d.std() / len(d) ** 0.5)
            return "A" if z > 1.96 else "B" if z < -1.96 else "inconclusive"
        """, ["Three things go wrong here: two concern the data, one the statistics.", "Print a few items sorted by question. Then check which questions occur in `train_docs`."], timeout=90),
], boss=True),
])
