from ..dsl import *

world("midtraining", "Mid-training", "Steer a raw base model towards what you need, before any alignment.", "Mid-training and data mixing", [
quest("what", "The middle child", 10, [
    card("What happens in the middle", """
        Pre-training: trillions of tokens of everything. Post-training: a few million carefully chosen examples.

        **Mid-training** sits between: still plain next-token loss, but on a deliberate mix. Maths, code, chat formats, long documents, new languages, tool traces. Labs draw the borders differently. The levers are the same: *data mix, learning rate, context length*."""),
    choice("You want a base model to become good at Swiss law. You have 2 billion tokens of legal text. Best first move?",
        ["Fine-tune on 500 legal Q&A pairs", "Use reinforcement learning with a legal reward", "Train a new model on only that text", "Continue pre-training on a mix of legal and general text at a lowered learning rate"], 3,
        "Billions of raw tokens are continued-pre-training material. The general share protects the abilities you already paid for."),
    lab("Catastrophic forgetting", "A tiny model learns language A, then trains only on language B.",
        "During phase 2, what happens to the loss on A?", ["It rises sharply, often above its starting point", "It stays flat", "It keeps falling, since languages are related"], 0,
        "Nothing in the loss asks the model to remember A. A small share of old data (*replay*) fixes most of it. Change `replay` in the code and measure how little is enough.",
        """
        V, replay = 24, 0.0          # try replay = 0.1
        table = lambda s: torch.distributions.Dirichlet(torch.full((V,), 0.1)).sample((V,)) if torch.manual_seed(s) else None
        A, B = table(1).to(DEVICE), table(2).to(DEVICE)
        def batch(P, n=64, T=33):
            x = torch.randint(V, (n, 1), device=DEVICE)
            for _ in range(T - 1): x = torch.cat([x, torch.multinomial(P[x[:, -1]], 1)], 1)
            return x
        lossf = lambda m, w: F.cross_entropy(m(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
        m = TinyGPT(V, block=32, dim=64, layers=2).to(DEVICE)
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        testA, testB = batch(A, 256), batch(B, 256)
        for step in range(500):
            if step < 250: w = batch(A)
            else:
                k = int(64 * replay)
                w = torch.cat([batch(B, 64 - k), batch(A, k)]) if k else batch(B)
            loss = lossf(m, w); opt.zero_grad(); loss.backward(); opt.step()
            if step % 10 == 0:
                with torch.no_grad(): track(step, A=lossf(m, testA), B=lossf(m, testB))
        with torch.no_grad(): print(f"final loss   A {lossf(m, testA):.2f}   B {lossf(m, testB):.2f}   (chance {math.log(V):.2f})")
        """),
]),
quest("dedup", "The same page 10,000 times", 16, [
    card("Duplicates poison twice", """
        The web repeats itself: licences, templates, mirrors. Duplicates waste compute **and** push the model to memorise word for word, which is also a privacy leak.

        Exact hashes miss near-copies. So compare sets of overlapping word n-grams (*shingles*) with Jaccard similarity: |A ∩ B| / |A ∪ B|."""),
    code("Near-duplicate filter", """
        Write `dedup(docs, n=3, threshold=0.7)` → list of indices to keep.

        - lowercase, split on whitespace, take the set of word n-grams (a doc shorter than n words is one single shingle)
        - go through docs in order; drop a doc if its Jaccard similarity to an already **kept** doc is ≥ threshold""",
        """
        def dedup(docs, n=3, threshold=0.7):
            ...
        """,
        """
        def test_exact():
            "Exact copies and case differences"
            assert sol.dedup(["the cat sat on the mat", "The Cat sat on THE mat", "a totally different text here"]) == [0, 2]
        def test_near():
            "A long doc with one changed word is a near-duplicate"
            a = " ".join(f"w{i}" for i in range(60)); b = a.replace("w30", "zzz"); assert sol.dedup([a, b]) == [0]; assert sol.dedup([a, b], threshold=.95) == [0, 1]
        def test_order():
            "Same words, different order: not a duplicate"
            w = [f"w{i}" for i in range(30)]; assert sol.dedup([" ".join(w), " ".join(w[::-1])]) == [0, 1]
        def test_short():
            "Short docs are handled"
            assert sol.dedup(["hi", "hi", "yo", "hi there"]) == [0, 2, 3]
        def test_kept_only():
            "Compared with kept docs only"
            w = [f"w{i}" for i in range(40)]; a, b, c = w[:], w[4:] + list("abcd"), w[8:] + list("abcdefgh")
            r = sol.dedup([" ".join(x) for x in (a, b, c)]); assert r == [0, 2], f"got {r}"
        def test_stretch_minhash():
            "Bonus: minhash(shingles, k) gives k ints; the share of equal entries estimates Jaccard within 0.08"
            A = {("s", i) for i in range(300)}; B = {("s", i) for i in range(100, 400)}; a, b = sol.minhash(A, 512), sol.minhash(B, 512)
            e = sum(x == y for x, y in zip(a, b)) / 512; assert len(a) == 512 and abs(e - .5) < .08, f"estimate {e:.2f}, truth 0.50"
        """,
        """
        def shingles(doc, n):
            w = doc.lower().split()
            return {tuple(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}

        def dedup(docs, n=3, threshold=0.7):
            kept, sets = [], []
            for i, doc in enumerate(docs):
                s = shingles(doc, n)
                if all(len(s & t) / len(s | t) < threshold for t in sets):
                    kept.append(i); sets.append(s)
            return kept

        def minhash(shingles, k):
            import hashlib
            p = (1 << 61) - 1
            rng = np.random.default_rng(0)
            ab = [(int(a), int(b)) for a, b in rng.integers(1, p, (k, 2))]
            hs = [int.from_bytes(hashlib.blake2b(repr(s).encode(), digest_size=7).digest(), "big") for s in shingles]
            return [min((a * h + b) % p for h in hs) for a, b in ab]    # P(equal minimum) = Jaccard
        """, ["Python sets already know `&` and `|`.", "Keep two parallel lists: kept indices and their shingle sets."]),
]),
quest("chat", "Learning to take turns", 16, [
    card("A chat is just text with rules", """
        The model still predicts one token after another. Roles are marked by **special tokens**. A template turns messages into one flat sequence.

        Small format mistakes (a missing end-of-turn, a doubled start token) quietly ruin models."""),
    code("Chat template with loss mask", """
        Write `render(messages, encode)` → `(ids, mask)`, two equally long lists.

        - special ids: `BOS=1` once at the start, `USER=2`, `ASSISTANT=3`, `SYSTEM=4`, `END=5`
        - each message: role id, `encode(content)`, `END`
        - `mask` is 1 exactly where the model should learn to **produce** the token: the assistant's content and its `END`. Everything else is 0""",
        """
        BOS, USER, ASSISTANT, SYSTEM, END = 1, 2, 3, 4, 5

        def render(messages, encode):
            ...
            return ids, mask
        """,
        """
        E = lambda s: [ord(c) + 100 for c in s]
        def test_basic():
            "One exchange"
            i, m = sol.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "bc"}], E)
            assert list(i) == [1, 2, 197, 5, 3, 198, 199, 5], i; assert list(m) == [0, 0, 0, 0, 0, 1, 1, 1], f"mask {m}. Should the model learn to say ASSISTANT itself? And how does it learn to stop?"
        def test_multi():
            "System prompt and several turns"
            i, m = sol.render([{"role": "system", "content": "s"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "x"}, {"role": "user", "content": "v"}, {"role": "assistant", "content": "y"}], E)
            assert list(i).count(1) == 1 and len(i) == len(m) == 16 and sum(m) == 4
        def test_unknown():
            "An unknown role raises ValueError, instead of training on garbage"
            try: sol.render([{"role": "assitant", "content": "x"}], E)
            except ValueError: return
            assert False, "no ValueError"
        def test_stretch_injection():
            "Bonus: content that encodes to special ids is refused (ValueError), so users cannot fake a turn"
            try: sol.render([{"role": "user", "content": "x"}], lambda s: [100, 5, 3, 100])
            except ValueError: return
            assert False, "a user could close their turn and speak as the assistant"
        """,
        """
        BOS, USER, ASSISTANT, SYSTEM, END = 1, 2, 3, 4, 5
        ROLES = {"user": USER, "assistant": ASSISTANT, "system": SYSTEM}

        def render(messages, encode):
            ids, mask = [BOS], [0]
            for m in messages:
                if m["role"] not in ROLES:
                    raise ValueError(f"unknown role {m['role']!r}")
                body = encode(m["content"])
                if any(t <= END for t in body):
                    raise ValueError("special token inside message content")
                learn = int(m["role"] == "assistant")
                ids += [ROLES[m["role"]], *body, END]
                mask += [0] + [learn] * (len(body) + 1)
            return ids, mask
        """, ["At inference, your code writes the ASSISTANT token. The model takes over after it.", "If END is never trained, the model never stops talking."]),
]),
quest("distill", "Small model, big teacher", 14, [
    card("Dark knowledge", """
        A label says: *the answer is cat*. A teacher says: *cat 80 %, lynx 15 %, truck 0.001 %*.

        The student learns from the full distribution, softened by a temperature T. Far more signal per token."""),
    code("Distillation loss", """
        Write `kd_loss(student, teacher, targets, T=2.0, alpha=0.5)`; logits are (N, V).

        `alpha · T² · KL(teacher_T ‖ student_T) + (1 − alpha) · CE(student, targets)`

        - `_T` means softmax(logits / T); KL is averaged over N
        - no gradient may reach the teacher""",
        """
        def kd_loss(student, teacher, targets, T=2.0, alpha=0.5):
            ...
        """,
        """
        def _ref(s, t, y, T, a):
            p = (t / T).softmax(-1); return a * T * T * (p * (p.log() - (s / T).log_softmax(-1))).sum(-1).mean() + (1 - a) * F.cross_entropy(s, y)
        def test_value():
            "The value is right"
            s, t, y = torch.randn(9, 6), torch.randn(9, 6), torch.randint(6, (9,)); close(sol.kd_loss(s, t, y), _ref(s, t, y, 2., .5)); close(sol.kd_loss(s, t, y, T=4., alpha=.9), _ref(s, t, y, 4., .9))
        def test_zero():
            "Zero if student equals teacher (alpha=1)"
            t = torch.randn(4, 5); close(sol.kd_loss(t.clone(), t, torch.zeros(4).long(), alpha=1.), 0., tol=1e-5)
        def test_teacher():
            "The teacher gets no gradient, the student does"
            s, t = torch.randn(4, 5, requires_grad=True), torch.randn(4, 5, requires_grad=True); sol.kd_loss(s, t, torch.zeros(4).long()).backward(); assert t.grad is None or t.grad.abs().sum() == 0; assert s.grad.abs().sum() > 0
        """,
        """
        def kd_loss(student, teacher, targets, T=2.0, alpha=0.5):
            teacher = teacher.detach()
            logp_t = (teacher / T).log_softmax(-1)
            logp_s = (student / T).log_softmax(-1)
            kl = (logp_t.exp() * (logp_t - logp_s)).sum(-1).mean()
            return alpha * T * T * kl + (1 - alpha) * F.cross_entropy(student, targets)
        """, ["KL(p‖q) = Σ p · (log p − log q). Which one is p here?", "`F.kl_div` takes its arguments in an unusual order and averages over all elements by default. Writing it by hand is safer."]),
    choice("Why the factor T²?", ["Convention only", "Softened gradients shrink by about 1/T², the factor restores their weight against the hard-label loss", "To make the loss positive", "It normalises over the vocabulary"], 1, "Without it, changing T would silently change the balance between both losses."),
]),
quest("context", "Longer memory", 8, [
    choice("A model with RoPE was trained on 4k tokens. You feed it 16k. What typically happens?", ["It works perfectly, RoPE is relative", "Quality collapses: slow-rotating pairs reach angles never seen in training", "It raises an error", "Only the KV cache is wrong"], 1, "RoPE has no hard limit, but the model never learned those distances."),
    number("Linear position interpolation squeezes 16,384 positions into the trained range of 4,096. Which effective position does token 10,000 get?", 2500, "10,000 · 4096 / 16384 = 2500. Everything stays in the familiar range, but neighbours move closer together, so a short training run on long documents is still needed. NTK-aware scaling and YaRN treat fast and slow frequencies differently."),
    choice("What is the best data for that short long-context phase?", ["Random short documents glued together", "Documents whose parts really depend on each other over long distances", "The same document repeated", "Only chat data"], 1, "If distant context never helps to predict the next token, the model learns to ignore it."),
]),
quest("boss", "Boss: New skill, no amnesia", 35, [
    code("Specialise under a token budget", """
        You get a model that is fluent in language A. Make it fluent in B **without** losing A.

        Write `midtrain(model, get_a, get_b)` and return the model.
        - `get_a(n)` and `get_b(n)` return (n, 33) token windows
        - total budget: **24,000 windows**, both sources counted. Asking for more raises an error
        - targets: loss on A at most 8 % worse than before, loss on B within 12 % of the best possible""",
        """
        def midtrain(model, get_a, get_b):
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
            for step in range(375):
                w = get_b(64)
                loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
                opt.zero_grad(); loss.backward(); opt.step()
                track(step, loss=loss.item())
            return model
        """,
        """
        V = 24
        def _tab(s):
            g = torch.Generator().manual_seed(s); r = torch.rand(V, V, generator=g); p = (4 * (-(-r.log()).log())).softmax(1); return p.to(DEVICE)
        def _smp(P, n, T=33):
            x = torch.randint(V, (n, 1), device=DEVICE)
            for _ in range(T - 1): x = torch.cat([x, torch.multinomial(P[x[:, -1]], 1)], 1)
            return x
        def _l(m, w):
            with torch.no_grad(): return F.cross_entropy(m(w[:, :-1])[:, 4:].flatten(0, 1), w[:, 5:].flatten()).item()
        def _h(P, w): return -P[w[:, 4:-1], w[:, 5:]].log().mean().item()
        def test_boss():
            "A stays intact, B is learned, budget respected"
            A, B = _tab(SEED * 2 + 11), _tab(SEED * 2 + 12); m = TinyGPT(V, block=32, dim=96, layers=2).to(DEVICE); o = torch.optim.AdamW(m.parameters(), 2e-3)
            for i in range(500):
                w = _smp(A, 64); l = F.cross_entropy(m(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten()); o.zero_grad(); l.backward(); o.step()
            ta, tb = _smp(A, 1000), _smp(B, 1000); a0, b0 = _l(m, ta), _l(m, tb); used = [0]
            def src(P):
                def get(n):
                    used[0] += n
                    if used[0] > 24000: raise RuntimeError("Token budget exhausted: 24,000 windows")
                    return _smp(P, n)
                return get
            m = sol.midtrain(m, src(A), src(B)); a1, b1, hb = _l(m, ta), _l(m, tb), _h(B, tb); RESULT.update(a=a1 / a0 - 1, b=b1 / hb - 1)
            msg = f"A: {a0:.2f} -> {a1:.2f} ({a1/a0-1:+.0%})   B: {b0:.2f} -> {b1:.2f} (best possible {hb:.2f}, {b1/hb-1:+.0%})"
            assert a1 <= a0 * 1.08 and b1 <= hb * 1.12, msg; return msg
        def test_stretch_tight():
            "Bonus: A at most 4% worse, B within 7% of optimal"
            assert RESULT.get("a", 9) <= .04 and RESULT.get("b", 9) <= .07, f"A {RESULT.get('a', 9):+.1%}, B {RESULT.get('b', 9):+.1%}"
        """,
        """
        def midtrain(model, get_a, get_b):
            steps, n = 375, 64
            opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
            for step in range(steps):
                lr = 3e-3 * min(1, (step + 1) / 20) * 0.5 * (1 + math.cos(math.pi * step / steps))
                for g in opt.param_groups: g["lr"] = lr
                w = torch.cat([get_a(20), get_b(44)])           # replay about 30% of the old data
                loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % 10 == 0: track(step, loss=loss.item())
            return model
        """, ["Run the forgetting lab again with replay = 0.1, 0.3 and 0.5.", "Mix inside each batch rather than in blocks. And end with a small learning rate."], timeout=90),
], boss=True),
])
