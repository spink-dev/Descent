from ..dsl import *

world("research", "Research craft", "Ask sharp questions, run fair experiments, believe your results last.", "Research methodology", [
quest("ablation", "One change at a time", 18, [
    card("What did the work?", """
        Your new method has three tricks and beats the baseline. Which trick was it? Maybe only one, or just the better-tuned learning rate.

        **Ablation**: remove one part at a time. With several seeds. Against a baseline you tuned just as hard."""),
    lab("The seed lottery", "The same tiny GPT, trained 6 times. Only the random seed changes.",
        "How large is the gap in validation loss between the best and the worst seed?", ["Exactly 0", "Noticeable: some hundredths", "More than 1.0"], 1,
        "Now read papers again that report a gain of 0.02 from a single run. The noise of your setup is the first thing you should measure.",
        """
        tr, va, V, _ = char_data()
        res = []
        for seed in range(6):
            torch.manual_seed(seed)
            m = TinyGPT(V, block=64, dim=64, layers=2).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
            for step in range(150):
                x, y = get_batch(tr, 64, 32)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 10 == 0: track(step, **{f"seed {seed}": loss.item()})
            res.append(val_loss(m, va, 64)); print(f"seed {seed}   val {res[-1]:.4f}")
        r = torch.tensor(res); print(f"spread {r.max() - r.min():.4f}   std {r.std():.4f}")
        """),
    code("Ablation engine", """
        Write `ablate(run, base, full, seeds)`.

        - `run(cfg, seed)` → loss (lower is better). `base` and `full` are dicts with the same keys
        - for every key whose value differs: run `full` with **only this key** reset to its `base` value
        - return `{key: (effect, stderr)}`: effect = mean over seeds of loss(without the trick) − loss(full), **paired by seed**, and its standard error (std with n − 1, divided by √n)
        - run `full` only once per seed. Compute is expensive""",
        """
        def ablate(run, base, full, seeds):
            ...
        """,
        """
        class R:
            def __init__(s): s.calls = []
            def __call__(s, c, seed):
                s.calls.append((tuple(sorted(c.items())), seed)); n = math.sin(seed * 12.9) * 5
                return 10 + n - 2 * (c["lr"] == 3) - .5 * (c["norm"] == "rms") + .1 * seed * (c["norm"] != "rms") - 0 * c["x"]
        B, Fu = dict(lr=1, norm="none", x=0, same=5), dict(lr=3, norm="rms", x=1, same=5)
        def test_effects():
            "Effects are right, despite strong seed noise"
            o = sol.ablate(R(), B, Fu, [0, 1, 2, 3]); close(o["lr"][0], 2.); close(o["norm"][0], .65); close(o["x"][0], 0.)
        def test_se():
            "The standard error is paired"
            o = sol.ablate(R(), B, Fu, [0, 1, 2, 3]); close(o["lr"][1], 0.); close(o["norm"][1], .1 * math.sqrt(5 / 3) / 2)
        def test_cost():
            "No wasted runs"
            r = R(); o = sol.ablate(r, B, Fu, [0, 1, 2]); assert "same" not in o; assert len(r.calls) == 12, f"{len(r.calls)} runs instead of 12"; assert len(set(r.calls)) == 12
        def test_pure():
            "The configs stay unchanged"
            b, f = dict(B), dict(Fu); sol.ablate(R(), b, f, [0, 1]); assert b == B and f == Fu
        """,
        """
        def ablate(run, base, full, seeds):
            ref = [run(dict(full), s) for s in seeds]
            out = {}
            for k in full:
                if full[k] == base[k]:
                    continue
                cfg = {**full, k: base[k]}
                d = torch.tensor([run(cfg, s) - r for s, r in zip(seeds, ref)], dtype=torch.double)
                out[k] = (d.mean().item(), (d.std() / len(d) ** 0.5).item())
            return out
        """, ["`{**full, k: base[k]}` creates a changed copy.", "Paired: first the difference per seed, then mean and std of the differences."]),
]),
quest("circuits", "Look inside", 14, [
    card("Induction heads", """
        In almost every transformer, heads emerge that do this: *I have seen this token before. What came next back then?* And they copy it.

        This simple circuit is seen as a main ingredient of in-context learning, and often appears as a sudden drop in the training loss."""),
    code("Find the induction head", """
        Test: random tokens, repeated once: `x = [r₁…r_n, r₁…r_n]`. An induction head at position i (second half) looks at position **i − n + 1**: the token *after* the earlier occurrence.

        - `induction_scores(att, n)`: `att` is (layers, heads, 2n, 2n), row = who is looking. Return (layers, heads): mean attention on the right position, for i from n to 2n − 1""",
        """
        def induction_scores(att, n):
            ...
        """,
        """
        def test_perfect():
            "A perfect induction head scores 1, a previous-token head about 0"
            n = 6; a = torch.zeros(2, 2, 12, 12); i = torch.arange(6, 12); a[0, 1, i, i - 5] = 1; j = torch.arange(1, 12); a[1, 0, j, j - 1] = 1; s = sol.induction_scores(a, n); close(s, [[0., 1.], [0., 0.]])
        def test_value():
            "Mean over all positions of the second half"
            a = torch.rand(3, 2, 10, 10); w = torch.stack([a[:, :, i, i - 4] for i in range(5, 10)]).mean(0); close(sol.induction_scores(a, 5), w)
        """,
        """
        def induction_scores(att, n):
            i = torch.arange(n, 2 * n, device=att.device)
            return att[:, :, i, i - n + 1].mean(-1)
        """, ["Draw it for n = 3: `a b c a b c`. Position 3 is the second a. Where should it look?", "Two index tensors in the last two dims pick single elements."]),
]),
quest("papers", "Read a paper in five minutes", 8, [
    card("The skeptic's order", """
        1. **Claim**: what exactly got better, in one sentence?
        2. **Main table**: against which baseline? Was it tuned as hard?
        3. **Error bars**: how many seeds?
        4. **Ablation**: which part does the work?
        5. **What would prove it wrong**, and did they try?

        Only then read the rest."""),
    choice("*'Our optimiser beats Adam by 12 %.'* Adam ran with its default learning rate, the new method was tuned over 50 settings. What do you conclude?", ["The new optimiser is better", "Adam is better", "Nothing: tuning effort and method are mixed up", "12 % is too little"], 2, "The most common flaw in ML papers. The same tuning budget for all, or the comparison says nothing."),
    choice("You have an exciting hypothesis. Which first experiment is best?", ["The largest run you can afford", "The cheapest one that could prove you wrong", "The one that will surely succeed", "A complete ablation table"], 1, "Cheap and falsifying. Most ideas die, so let them die on day one and not after a month."),
    choice("Your result is much better than expected. What do you do first?", ["Post it", "Scale up", "Look for a bug: leaks, wrong split, metric", "Write the paper"], 2, "Surprisingly good results are bugs until proven otherwise."),
]),
quest("ideas", "Where do ideas come from?", 25, [
    card("Four idea machines", """
        Ideas do not fall from the sky. They come from doing, mostly from these four:

        - **Surprise**: a curve you cannot explain. Write it down at once
        - **Remove**: which part can go without anyone noticing?
        - **Transplant**: what works in field A and was never tried in B?
        - **Stretch**: does it still hold with 10 times more, or 10 times less?

        Use *Parked thoughts* on the start page as your idea book."""),
    choice("You wonder: *Would tokens learn better if the model saw rare words more often?* What is the best first experiment?",
        ["Train a 1B model for a week with the new sampling", "A tiny model, 5 minutes, two arms that differ only in the sampling, 3 seeds each, prediction written down first", "Read papers for a month", "Ask others whether it would work"], 1,
        "The cheapest experiment that could prove you wrong. If the effect is not visible small, you have lost 5 minutes. If it is, you have a reason to go bigger."),
    choice("Which of these is a **testable** hypothesis?", ["Attention is important", "Our model will understand language better", "Without warmup, a 4-layer model ends with a higher validation loss than with it, at the same number of steps", "Bigger batches are interesting"], 2,
        "It names what changes, what stays equal, what is measured and which direction you expect. If no result could embarrass you, it is not a hypothesis."),
    code("Your first own experiment", """
        No right answer this time. Ask your **own** question about the tiny language model below.

        - `QUESTION`: one sentence. `PREDICTION`: `"A"`, `"B"` or `"same"`: which one ends with the lower loss?
        - `A` and `B`: settings for `train`. Exactly **one** setting may differ
        - `verdict(a, b)`: two lists of losses, one per seed. Return `"A"` or `"B"` (lower mean) if the means differ by more than **2 standard errors**, else `"same"`. Standard error = √(var(a)/n + var(b)/n), with the sample variance (n − 1)

        The app runs both arms with 3 seeds. Being wrong costs nothing here. Not predicting would.""",
        """
        def train(seed, layers=2, dim=64, lr=3e-3, warmup=0, batch=32, weight_decay=0.01, softmax="sink", steps=200):
            torch.manual_seed(seed)
            tr, va, V, _ = char_data()
            m = TinyGPT(V, block=64, dim=dim, layers=layers, softmax=softmax).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
            for step in range(steps):
                opt.param_groups[0]["lr"] = lr * min(1, (step + 1) / max(1, warmup))
                x, y = get_batch(tr, 64, batch)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
            return val_loss(m, va, 64, 10)

        QUESTION = ""
        PREDICTION = ""
        A = dict()
        B = dict()

        def verdict(a, b):
            ...
        """,
        """
        def test_plan():
            "A question, a prediction, and exactly one difference"
            assert len(sol.QUESTION.split()) >= 5, "write your question as a full sentence"; assert sol.PREDICTION in ("A", "B", "same"), "commit to A, B or same"
            import inspect; d = {k: p.default for k, p in inspect.signature(sol.train).parameters.items() if k != "seed"}; a, b = {**d, **sol.A}, {**d, **sol.B}; n = [k for k in a.keys() | b.keys() if a.get(k) != b.get(k)]; assert len(n) == 1, f"{len(n)} settings differ {n}. Then you cannot tell which one did it"
        def test_verdict():
            "The verdict respects the noise"
            assert sol.verdict([1., 1.01, .99], [2., 2.01, 1.99]) == "A" and sol.verdict([2., 2.01, 1.99], [1., 1.01, .99]) == "B"; assert sol.verdict([1., 2., 3.], [1.5, 2.5, 3.5]) == "same", "a difference of 0.5 with this much noise means nothing"
            assert sol.verdict([1., 1.2, 1.4], [1.3, 1.5, 1.7]) == "same", "check the standard error: sample variance divided by n, for both arms"
        def test_run():
            "The experiment runs"
            a, b = [sol.train(s, **sol.A) for s in range(3)], [sol.train(s, **sol.B) for s in range(3)]; v = sol.verdict(a, b); return f"A {sum(a) / 3:.3f}, B {sum(b) / 3:.3f} → {v}. You predicted {sol.PREDICTION}: " + ("right" if v == sol.PREDICTION else "surprise! Park a thought about why")
        """,
        """
        def train(seed, layers=2, dim=64, lr=3e-3, warmup=0, batch=32, weight_decay=0.01, softmax="sink", steps=200):
            torch.manual_seed(seed)
            tr, va, V, _ = char_data()
            m = TinyGPT(V, block=64, dim=dim, layers=layers, softmax=softmax).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=weight_decay)
            for step in range(steps):
                opt.param_groups[0]["lr"] = lr * min(1, (step + 1) / max(1, warmup))
                x, y = get_batch(tr, 64, batch)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
            return val_loss(m, va, 64, 10)

        QUESTION = "Does a wider model reach a lower loss in the same number of steps?"
        PREDICTION = "B"
        A = dict(dim=32)
        B = dict(dim=128)

        def verdict(a, b):
            a, b = torch.tensor(a), torch.tensor(b)
            se = (a.var() / len(a) + b.var() / len(b)).sqrt()
            diff = a.mean() - b.mean()
            if diff.abs() <= 2 * se:
                return "same"
            return "B" if diff > 0 else "A"
        """, ["Look at the arguments of `train`. Which one do you have a gut feeling about?", "`torch.tensor(a).var()` is already the sample variance.", "Lower loss is better. So if mean(a) is larger, B wins."], timeout=180),
]),
quest("boss", "Boss: Predict the giant", 45, [
    code("Forecast before you spend", """
        You are the scaling team. The big run costs **10⁸ units**. You get **10⁴ units** for experiments.

        Write `forecast(run, budget, big)` → `(N, loss)`:
        - `run(n, d)` trains a model with n parameters on d tokens and returns its loss, with a little noise. Cost: **n · d** units. Exceeding the budget raises an error. n and d are floats ≥ 1
        - hidden law: loss = E + A·n^(−α) + B·d^(−β), with exponents between 0.2 and 0.7
        - return the best n for the big run (then d = big / n), and the loss you predict

        Your n must land within **3 %** of the best possible loss, your prediction within **4 %**, in at least 8 of 10 worlds.""",
        """
        def forecast(run, budget, big):
            ...
            return N, loss
        """,
        """
        def _w(rng):
            E, A, B, a, b = rng.uniform(1, 2), rng.uniform(2, 5), rng.uniform(2, 5), rng.uniform(.3, .6), rng.uniform(.3, .6); L = lambda n, d: E + A * n ** -a + B * d ** -b; return L
        def test_boss():
            "Right in at least 8 of 10 worlds"
            import random; rng = random.Random(SEED + 3); ok, log = 0, []
            for i in range(10):
                L = _w(rng); spent = [0.]
                def run(n, d):
                    n, d = float(n), float(d); assert n >= 1 and d >= 1, "n and d must be at least 1"; spent[0] += n * d
                    if spent[0] > 1e4 * 1.0001: raise RuntimeError("Budget exceeded")
                    return L(n, d) * (1 + rng.gauss(0, .002))
                N, p = sol.forecast(run, 1e4, 1e8); N, p = float(N), float(p); best = min(L(10 ** (k / 50), 1e8 / 10 ** (k / 50)) for k in range(401)); real = L(N, 1e8 / N); g = real <= best * 1.03 and abs(p / real - 1) <= .04; ok += g; log.append(f"{real/best-1:+.1%}/{p/real-1:+.1%}")
            RESULT["ok"] = ok; m = f"{ok}/10 worlds. (allocation loss / forecast error): " + "  ".join(log); assert ok >= 8, m; return m
        """,
        """
        def forecast(run, budget, big):
            # Cheap runs along both axes: tiny n with many tokens, tiny d with many parameters
            pts, spend = [], 0.0
            plan = [(n, d) for n in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) for d in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024) if n * d <= 256]
            plan += [(1, 1024), (1024, 1), (2, 512), (512, 2)]
            plan.sort(key=lambda p: p[0] * p[1])
            for n, d in plan:
                if spend + n * d <= budget:
                    spend += n * d
                    pts.append((n, d, run(n, d)))
            t = torch.tensor(pts, dtype=torch.double)
            n, d, y = t.T
            best = None
            grid = torch.linspace(0.2, 0.7, 51, dtype=torch.double)
            for a in grid:                                       # for fixed exponents the law is linear
                for b in grid:
                    X = torch.stack([torch.ones_like(n), n ** -a, d ** -b], 1) / y[:, None]
                    c = torch.linalg.solve(X.T @ X, X.T @ torch.ones_like(y))
                    err = ((X @ c - 1) ** 2).sum()
                    if best is None or err < best[0]:
                        best = (err, a, b, c)
            _, a, b, (E, A, B) = best
            N = 10 ** torch.linspace(0, 8, 2001, dtype=torch.double)
            L = E + A * N ** -a + B * (big / N) ** -b
            i = L.argmin()
            return N[i].item(), L[i].item()
        """, ["For fixed α and β, the law is *linear* in E, A and B. Then a grid over two numbers is enough.", "Which measurements tell you most about α? You need a large range in n, and that is cheap when d is small.", "Many cheap points average out the noise. Weight relative errors, not absolute ones."], timeout=90),
], boss=True),
])
