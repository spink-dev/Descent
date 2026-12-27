from ..dsl import *

world("pretraining", "Pre-training", "Turn compute and text into a base model, without wasting either.", "Pre-training", [
quest("schedule", "The learning-rate dial", 14, [
    lab("Too cold, just right, too hot", "Three identical small GPTs learn Python's docs. Only the learning rate differs.",
        "Which run has the lowest loss after 150 steps?", ["1e-5", "1e-3", "1e-1"], 1,
        "1e-5 barely moves and 1e-1 blows the model apart. The best rate usually lives just below the edge of instability. If you may tune only one thing, tune this.",
        """
        tr, va, V, _ = char_data()
        for lr in [1e-5, 1e-3, 1e-1]:
            torch.manual_seed(0)
            m = TinyGPT(V, block=64, dim=96, layers=2).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=lr)
            for step in range(150):
                x, y = get_batch(tr, 64, 64)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 5 == 0: track(step, **{f"lr {lr:g}": min(loss.item(), 6)})
            print(f"lr {lr:g}   val loss {val_loss(m, va, 64):.3f}")
        """),
    code("Warmup and cosine", """
        Write `lr_at(step, max_lr, min_lr, warmup, total)`:

        - linear warmup: step 0 gives `max_lr / warmup`, step `warmup − 1` gives `max_lr`
        - then a half cosine, from `max_lr` at step `warmup` down to `min_lr` at step `total`
        - after `total`: stays at `min_lr`""",
        """
        def lr_at(step, max_lr, min_lr, warmup, total):
            ...
        """,
        """
        A = dict(max_lr=1., min_lr=.1, warmup=10, total=110)
        def test_warmup():
            "Warmup is linear and never zero"
            close(sol.lr_at(0, **A), .1); close(sol.lr_at(4, **A), .5); close(sol.lr_at(9, **A), 1.)
        def test_cosine():
            "Peak, middle and end of the cosine"
            close(sol.lr_at(10, **A), 1.); close(sol.lr_at(60, **A), .55); close(sol.lr_at(35, **A), .1 + .45 * (1 + math.cos(math.pi / 4)))
        def test_after():
            "Stays at min_lr afterwards"
            close(sol.lr_at(110, **A), .1); close(sol.lr_at(5000, **A), .1)
        def test_no_warmup():
            "warmup=0 does not crash"
            close(sol.lr_at(0, 1., 0., 0, 100), 1.)
        """,
        """
        def lr_at(step, max_lr, min_lr, warmup, total):
            if step < warmup:
                return max_lr * (step + 1) / warmup
            if step >= total:
                return min_lr
            t = (step - warmup) / (total - warmup)
            return min_lr + 0.5 * (max_lr - min_lr) * (1 + math.cos(math.pi * t))
        """, ["Three cases, three returns.", "In the cosine phase, compute progress t from 0 to 1 first."]),
]),
quest("accum", "Big batch, small GPU", 14, [
    code("Gradient accumulation and clipping", """
        Write `accum_step(model, opt, micro, max_norm)`:

        - `micro`: list of `(x, y)` micro-batches, possibly of **different sizes**
        - one optimiser step that equals training on all of them as **one** batch, with mean cross-entropy
        - clip the total gradient norm to `max_norm`
        - return the norm **before** clipping, as a float""",
        """
        def accum_step(model, opt, micro, max_norm):
            ...
        """,
        """
        import copy
        def _go(sizes, mn):
            a = nn.Linear(6, 4); b = copy.deepcopy(a); X, Y = torch.randn(sum(sizes), 6) * 3, torch.randint(4, (sum(sizes),))
            oa, ob = torch.optim.SGD(a.parameters(), .5), torch.optim.SGD(b.parameters(), .5)
            F.cross_entropy(a(X), Y).backward(); a_dirty = None
            b.weight.grad = torch.ones_like(b.weight)    # stale gradient from earlier
            n = sol.accum_step(b, ob, list(zip(X.split(sizes), Y.split(sizes))), mn); m = nn.utils.clip_grad_norm_(a.parameters(), mn); oa.step(); return a, b, n, m
        def test_equal():
            "Equal micro-batches match one big batch"
            a, b, *_ = _go([4, 4, 4], 1e9); close(b.weight, a.weight, tol=1e-5)
        def test_uneven():
            "Uneven micro-batches match too"
            a, b, *_ = _go([1, 7, 3], 1e9); close(b.weight, a.weight, tol=1e-5)
        def test_clip():
            "Clipping acts on the total norm across all parameters"
            a, b, n, m = _go([5, 3], .1); close(b.weight, a.weight, tol=1e-5); close(b.bias, a.bias, tol=1e-5)
        def test_norm():
            "Returns the norm before clipping"
            _, _, n, m = _go([5, 3], .1); assert isinstance(n, float), type(n); close(n, m, tol=1e-4)
        """,
        """
        def accum_step(model, opt, micro, max_norm):
            total = sum(len(y) for _, y in micro)
            opt.zero_grad()
            for x, y in micro:
                loss = F.cross_entropy(model(x), y, reduction="sum") / total
                loss.backward()                       # .grad accumulates for us
            params = [p for p in model.parameters() if p.grad is not None]
            norm = torch.stack([p.grad.norm() for p in params]).norm()
            if norm > max_norm:
                for p in params:
                    p.grad *= max_norm / (norm + 1e-6)
            opt.step()
            return norm.item()
        """, ["A mean of means is not the mean when sizes differ. What should each micro-batch be divided by?", "The total norm is the norm of the vector of all norms."], forbid=["clip_grad_norm_"]),
    choice("Loss spikes now and then, and training sometimes never recovers. What is the first, cheapest defence?",
        ["A bigger model", "Gradient clipping and a look at the batches that cause spikes", "Remove weight decay", "Double the learning rate"], 1,
        "Clipping caps the damage of one bad batch. Then find out *why*: often it is garbage data."),
]),
quest("precision", "Cheap numbers", 10, [
    lab("256 + 1", "bfloat16 has the range of float32 but only 8 bits of precision.",
        "In bfloat16, what is 256 + 1?", ["257", "256", "inf", "258"], 1,
        "Between 256 and 512, bf16 can only step by 2. Small updates vanish into large weights. That is why master weights stay in float32, while the matrix maths runs in bf16.",
        """
        x = torch.tensor(256.0, dtype=torch.bfloat16)
        print("256 + 1 =", (x + 1).item(), "  256 + 2 =", (x + 2).item())
        w = torch.ones((), dtype=torch.bfloat16)
        for _ in range(1000): w += 1e-3
        print("1 + 1000 x 0.001 in bf16 =", w.item())
        print("fp16 max", torch.finfo(torch.float16).max, "  bf16 max", torch.finfo(torch.bfloat16).max)
        """),
    number("AdamW in float32 stores weights, gradients and two moments. How many GB for a 7-billion-parameter model? (GB = 10⁹ bytes)", 112, "4 numbers × 4 bytes × 7·10⁹ = 112 GB, before a single activation. This is why training needs sharding across GPUs (ZeRO, FSDP).", unit="GB"),
    choice("Activation checkpointing saves memory by…", ["storing activations on disk", "compressing weights", "recomputing activations during backward instead of storing them all", "skipping layers"], 2, "It trades about one extra forward pass of compute for a large drop in activation memory."),
]),
quest("scaling", "Laws of scale", 16, [
    card("Predict before you spend", """
        Loss falls as a **power law** in compute, parameters and data: a straight line on log-log axes.

        So you train small models, fit the line, and predict the big one *before* paying for it.
        Chinchilla's finding: for a fixed budget, use roughly **20 tokens per parameter**. FLOPs ≈ 6 · parameters · tokens."""),
    number("Your budget is 1.2·10²¹ FLOPs. With 20 tokens per parameter and FLOPs = 6·N·D: how many billion parameters?", 3.162, "6 · N · 20N = 120 N² = 1.2·10²¹ → N² = 10¹⁹ → N ≈ 3.16·10⁹. Tokens: 63 billion.", unit="billion"),
    code("Fit a scaling law", """
        Write `fit_power(x, y)` for `y = a · x^(−b)`. Return `(a, b)` as floats.
        Data has a bit of multiplicative noise and spans several orders of magnitude.

        Then `predict(a, b, x)`.""",
        """
        def fit_power(x, y):
            ...

        def predict(a, b, x):
            ...
        """,
        """
        def test_exact():
            "Exact on clean data"
            x = torch.logspace(3, 8, 6); a, b = sol.fit_power(x, 20 * x ** -.12); close(a, 20., tol=.05); close(b, .12, tol=1e-3)
        def test_noise():
            "Robust on noisy data"
            x = torch.logspace(3, 8, 20); a, b = sol.fit_power(x, 8 * x ** -.08 * (1 + .01 * torch.randn(20))); close(b, .08, tol=.004)
        def test_extrapolate():
            "Predicts 1000 times beyond the data within 2%"
            x = torch.logspace(3, 7, 9); a, b = sol.fit_power(x, 12 * x ** -.1); p = float(sol.predict(a, b, 1e10)); assert abs(p / 1.2 - 1) < .02, f"{p:.3f} instead of 1.2"
        """,
        """
        def fit_power(x, y):
            lx, ly = x.double().log(), y.double().log()
            slope = ((lx - lx.mean()) * (ly - ly.mean())).sum() / ((lx - lx.mean()) ** 2).sum()
            return (ly.mean() - slope * lx.mean()).exp().item(), -slope.item()

        def predict(a, b, x):
            return a * x ** -b
        """, ["Take logs of both sides. What shape is the relation now?", "log y = log a − b · log x: ordinary least squares."]),
    choice("Many deployed models are trained with far *more* than 20 tokens per parameter. Why is that rational?", ["Chinchilla was wrong about everything", "Small models are cheaper to run, so extra training compute pays back at inference time", "More tokens always cost less", "GPUs prefer small batches"], 1,
        "Chinchilla minimises training cost for a given loss. If millions of people use the model, inference cost dominates, and a smaller, longer-trained model wins."),
]),
quest("corpus", "Build your own corpus", 25, [
    card("From the web to tokens", """
        A pre-training corpus is a funnel: **extract** text from HTML, keep the right **language**, drop **junk**, remove **duplicates**, **mix** the sources, then tokenise.

        Typically most of the crawl gets thrown away. Look at 50 random documents after every stage. No metric replaces that."""),
    code("Page to text", """
        Write `extract(html)` → the readable text.

        - drop everything inside `script`, `style`, `nav`, `header` and `footer`
        - each `p`, `h1`, `h2`, `h3`, `li` becomes its own line, whitespace squeezed to single spaces, empty lines gone
        - text outside these tags is ignored. Entities like `&amp;` become normal characters

        Python's built-in `html.parser.HTMLParser` is all you need.""",
        """
        from html.parser import HTMLParser

        SKIP = {"script", "style", "nav", "header", "footer"}
        KEEP = {"p", "h1", "h2", "h3", "li"}

        class Reader(HTMLParser):
            def __init__(self):
                super().__init__()
                self.lines, self.current, self.skipping = [], None, 0

            def handle_starttag(self, tag, attrs):
                ...

            def handle_endtag(self, tag):
                ...

            def handle_data(self, data):
                ...

        def extract(html):
            r = Reader()
            r.feed(html)
            return "\\n".join(r.lines)
        """,
        """
        def test_basic():
            "Text in, navigation and scripts out"
            h = "<html><header><p>Logo</p></header><nav><ul><li>Home</li></ul></nav><h1>Cats</h1><script>var p='<p>x</p>';</script><p>Cats  sleep\\n a lot.</p><footer><p>Imprint</p></footer></html>"; r = sol.extract(h); assert r == "Cats\\nCats sleep a lot.", repr(r)
        def test_inline():
            "Bold words and links stay inside their sentence"
            r = sol.extract("<div>menu</div><p>A <b>bold</b> <a href='#'>link</a> &amp; more</p><p> </p><ul><li>one</li><li>two</li></ul>"); assert r == "A bold link & more\\none\\ntwo", repr(r)
        def test_after():
            "Reading continues after a skipped part"
            r = sol.extract("<nav><div><p>x</p></div></nav><p>y</p>"); assert r == "y", repr(r)
        """,
        """
        from html.parser import HTMLParser

        SKIP = {"script", "style", "nav", "header", "footer"}
        KEEP = {"p", "h1", "h2", "h3", "li"}

        class Reader(HTMLParser):
            def __init__(self):
                super().__init__()
                self.lines, self.current, self.skipping = [], None, 0

            def handle_starttag(self, tag, attrs):
                if tag in SKIP:
                    self.skipping += 1
                elif tag in KEEP and not self.skipping:
                    self.current = []

            def handle_endtag(self, tag):
                if tag in SKIP:
                    self.skipping -= 1
                elif tag in KEEP and self.current is not None:
                    line = " ".join("".join(self.current).split())
                    if line:
                        self.lines.append(line)
                    self.current = None

            def handle_data(self, data):
                if self.current is not None and not self.skipping:
                    self.current.append(data)

        def extract(html):
            r = Reader()
            r.feed(html)
            return "\\n".join(r.lines)
        """, ["`current` is a list while you are inside a paragraph, and None outside.", "Count how deep you are inside skipped tags: +1 at the start tag, −1 at the end tag.", "`\" \".join(text.split())` squeezes all whitespace."]),
    code("Junk or not?", """
        Write `why_drop(doc)`: return the **first** reason that applies, or `None` to keep the document.

        1. `"short"`: fewer than 50 words
        2. `"symbols"`: more than 20 % of the non-space characters are neither letters nor digits
        3. `"repetitive"`: fewer than 30 % of the words are different (lower case)
        4. `"list"`: more than half of the non-empty lines have fewer than 4 words

        Returning the reason instead of True/False is a pro habit: it tells you which rule eats your data.""",
        """
        def why_drop(doc):
            ...
        """,
        """
        W = "the quick brown fox jumps over one lazy dog while seven small birds watch from an old oak tree near our quiet river and nobody in town ever asks why they always come back when autumn wind turns cold because everybody already knows that this place simply feels like home to them".split()
        def test_keep():
            "Normal prose stays"
            r = sol.why_drop(" ".join(W)); assert r is None, r
        def test_rules():
            "Each rule fires with its own reason"
            assert sol.why_drop("too short") == "short"; assert sol.why_drop(" ".join(w + " ###" for w in W)) == "symbols"; assert sol.why_drop("buy now cheap shoes " * 30) == "repetitive"; r = sol.why_drop("\\n".join(" ".join(W[i:i + 2]) for i in range(0, len(W), 2))); assert r == "list", r
        def test_order():
            "The first reason wins, empty text does not crash"
            assert sol.why_drop("") == "short" and sol.why_drop("$$$ " * 60) == "symbols"
        """,
        """
        def why_drop(doc):
            words = doc.lower().split()
            if len(words) < 50:
                return "short"
            chars = [c for c in doc if not c.isspace()]
            if sum(not c.isalnum() for c in chars) / len(chars) > 0.2:
                return "symbols"
            if len(set(words)) / len(words) < 0.3:
                return "repetitive"
            lines = [l for l in doc.splitlines() if l.strip()]
            if sum(len(l.split()) < 4 for l in lines) / len(lines) > 0.5:
                return "list"
            return None
        """, ["One `if` per rule, in the given order. Return right away.", "`c.isalnum()` is True for letters and digits. `len(set(words))` counts different words."]),
    choice("Your quality filter removes 60 % of the web, but 95 % of all forum posts in Swiss German. What do you do?", ["Nothing, quality first", "Check what the rule keys on, and set thresholds per language or source", "Remove the filter", "Translate the posts first"], 1,
        "Filters learn or encode what *standard* looks like and quietly erase dialects and minorities. Always break the drop rate down by group."),
]),
quest("datasets", "The data kitchen", 20, [
    card("Hugging Face datasets in one minute", """
        A `Dataset` is a table on disk that behaves like a list. `map` changes rows, `filter` drops rows, and results are cached.

        Too big for your disk? `streaming=True` gives you an endless tap instead of a bucket.""",
        """
        ds = load_dataset("name/of-dataset", split="train")   # from the Hub
        ds = Dataset.from_dict({"text": ["a", "b"]})          # from Python
        ds[0]  ->  {"text": "a"}        ds["text"]  ->  the column
        ds.map(lambda r: {"n": len(r["text"])})               # adds a column
        ds.filter(lambda r: r["n"] > 100)
        ds.train_test_split(test_size=0.1, seed=0)            # ["train"], ["test"]
        """),
    code("Clean, split, no leaks", """
        Write `prepare(ds, seed=0)` for a Dataset with the columns `text` and `url`.

        - strip whitespace at both ends of `text`, drop rows that are then empty
        - keep only the **first** row for each text
        - add a column `words` (number of words), remove `url`
        - shuffle and split with `train_test_split(test_size=0.2, seed=seed)`. Return `(train, test)`

        Why remove duplicates **before** the split?""",
        """
        def prepare(ds, seed=0):
            ...
            return train, test
        """,
        """
        def _ds():
            import datasets; datasets.disable_progress_bars(); t = [f"text number {i} " + "x " * (i % 5) for i in range(50)]; return datasets.Dataset.from_dict({"text": t + ["  " + x for x in t[:30]] + ["", "   "], "url": ["u"] * 82})
        def test_rows():
            "50 different texts remain, in two parts"
            a, b = sol.prepare(_ds()); assert (len(a), len(b)) == (40, 10), f"{len(a)} and {len(b)} rows"
        def test_leak():
            "No text is in both parts"
            a, b = sol.prepare(_ds()); assert not set(a["text"]) & set(b["text"]), "test texts are also in the training part"; assert all(x == x.strip() and x for x in a["text"])
        def test_columns():
            "Columns: text and words"
            a, _ = sol.prepare(_ds()); assert sorted(a.column_names) == ["text", "words"], a.column_names; assert all(r["words"] == len(r["text"].split()) for r in a)
        def test_seed():
            "Same seed, same split"
            assert list(sol.prepare(_ds(), 1)[1]["text"]) == list(sol.prepare(_ds(), 1)[1]["text"]) != list(sol.prepare(_ds(), 2)[1]["text"])
        """,
        """
        def prepare(ds, seed=0):
            ds = ds.map(lambda r: {"text": r["text"].strip()})
            ds = ds.map(lambda r: {"words": len(r["text"].split())}, remove_columns=["url"])
            seen, keep = set(), []
            for i, text in enumerate(ds["text"]):
                if text and text not in seen:
                    seen.add(text)
                    keep.append(i)
            parts = ds.select(keep).train_test_split(test_size=0.2, seed=seed)
            return parts["train"], parts["test"]
        """, ["`ds.select(list_of_row_numbers)` keeps exactly these rows.", "Collect the row numbers in a normal loop with a `set` of texts you have seen.", "`map` can remove columns: `remove_columns=[\"url\"]`."]),
    code("Drink from the tap", """
        Write `mixed_stream(sources, weights, seed)`: a **generator** that never ends.

        - `sources`: list of functions. Each call returns a fresh iterator over documents (one pass over that source)
        - each time: pick a source at random with probability ∝ `weights`, yield its next document
        - a source that runs dry starts again from the beginning
        - never load a source completely: read only what you yield""",
        """
        import random

        def mixed_stream(sources, weights, seed):
            rng = random.Random(seed)
            ...
            while True:
                ...
                yield doc
        """,
        """
        import itertools
        def _s(name, n, log=None):
            def f():
                for i in range(n):
                    if log is not None: log.append(name)
                    yield f"{name}{i}"
            return f
        def test_mix():
            "The mix follows the weights"
            x = [d[0] for d in itertools.islice(sol.mixed_stream([_s("a", 9999), _s("b", 9999)], [3, 1], SEED), 4000)]; r = x.count("a") / 4000; assert abs(r - .75) < .03, f"{r:.0%} from a, expected 75 %"
        def test_restart():
            "A small source starts again, in order"
            assert list(itertools.islice(sol.mixed_stream([_s("a", 3)], [1], 0), 7)) == ["a0", "a1", "a2", "a0", "a1", "a2", "a0"]
        def test_lazy():
            "Reads only what it yields"
            log = []; list(itertools.islice(sol.mixed_stream([_s("a", 10**9, log), _s("b", 10**9, log)], [1, 1], 0), 20)); assert len(log) <= 22, f"read {len(log)} documents to yield 20"
        """,
        """
        import random

        def mixed_stream(sources, weights, seed):
            rng = random.Random(seed)
            taps = [s() for s in sources]
            while True:
                i = rng.choices(range(len(sources)), weights)[0]
                try:
                    doc = next(taps[i])
                except StopIteration:
                    taps[i] = sources[i]()
                    doc = next(taps[i])
                yield doc
        """, ["`yield` hands out one value and pauses the function until the next one is wanted.", "`next(iterator)` raises `StopIteration` when it is empty. Catch it and open the source again."]),
    choice("You stream a corpus that is sorted by website, and shuffle with a buffer of 1,000 documents. What is the risk?", ["None, it is shuffled", "Documents of one site still arrive in clumps, because the buffer only mixes neighbours", "It uses too much memory", "Documents get lost"], 1,
        "A small buffer mixes locally. Shuffle the *shards* (files) as well, or once properly before you write them."),
]),
quest("sampling", "Let it speak", 12, [
    code("Temperature, top-k, top-p", """
        Write `filter_probs(logits, temperature=1.0, top_k=None, top_p=None)` for one 1-D logits vector. Return probabilities.

        - order: temperature → top-k → top-p → renormalise
        - top-p keeps the **smallest** set of most likely tokens whose total reaches at least p, and always at least one token
        - `temperature=0` means greedy: all mass on the argmax""",
        """
        def filter_probs(logits, temperature=1.0, top_k=None, top_p=None):
            ...
        """,
        """
        P = torch.tensor([.5, .25, .15, .1]); L = P.log()
        def test_plain():
            "No filters: a plain softmax"
            close(sol.filter_probs(L), P)
        def test_temp():
            "Low temperature sharpens, and 0 is greedy"
            close(sol.filter_probs(L, temperature=.5), P ** 2 / (P ** 2).sum()); close(sol.filter_probs(L, temperature=0), [1., 0, 0, 0])
        def test_topk():
            "top-k keeps k tokens"
            close(sol.filter_probs(L, top_k=2), [2/3, 1/3, 0, 0]); close(sol.filter_probs(L, top_k=99), P)
        def test_topp():
            "top-p keeps the smallest sufficient set"
            close(sol.filter_probs(L, top_p=.7), [2/3, 1/3, 0, 0]); close(sol.filter_probs(L, top_p=.8), torch.tensor([.5, .25, .15, 0]) / .9); close(sol.filter_probs(L, top_p=.01), [1., 0, 0, 0])
        def test_order():
            "Works when logits are not sorted"
            close(sol.filter_probs(L[[2, 0, 3, 1]], top_p=.7), [0, 2/3, 0, 1/3])
        """,
        """
        def filter_probs(logits, temperature=1.0, top_k=None, top_p=None):
            if temperature == 0:
                return F.one_hot(logits.argmax(), len(logits)).float()
            p = (logits / temperature).softmax(-1)
            if top_k is not None and top_k < len(p):
                p = torch.where(p >= p.topk(top_k).values[-1], p, 0)
                p = p / p.sum()
            if top_p is not None:
                s, i = p.sort(descending=True)
                before = s.cumsum(0) - s             # mass ahead of each token
                s = torch.where(before < top_p, s, 0)
                p = torch.zeros_like(p).scatter(0, i, s)
            return p / p.sum()
        """, ["For top-p: sort, cumulate. Keep a token if the mass *before* it is still below p.", "Undo the sort with `scatter` and the sort indices."]),
]),
quest("boss", "Boss: The 60-second run", 45, [
    code("Pre-train under a budget", """
        One minute of compute. Get the best language model you can from Python's docs, at character level.

        Write `pretrain(train_ids, vocab, seconds)` and return a model that maps (B, T) ids to logits, for T up to 128.

        - you decide: model size, batch, schedule, precision, dropout
        - target: validation loss **≤ 1.30** on a GPU (≤ 1.95 on a CPU)
        - stay within `seconds`, about 60

        Watch your curves. Change one thing at a time.""",
        """
        import time

        def pretrain(train_ids, vocab, seconds):
            t0 = time.time()
            model = TinyGPT(vocab, block=128, dim=64, layers=2).to(DEVICE)
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            step = 0
            while time.time() - t0 < seconds - 3:
                x, y = get_batch(train_ids, 32, 16)
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                loss.backward()
                opt.step()
                if step % 20 == 0:
                    track(step, train=loss.item())
                step += 1
            return model
        """,
        """
        LIM = 1.30 if DEVICE == "cuda" else 1.95
        def test_boss():
            "Validation loss under the target, inside the time budget"
            import time; tr, va, V, dec = char_data(); t = time.time(); m = sol.pretrain(tr, V, 60); s = time.time() - t
            assert s < 66, f"took {s:.0f}s"; l = val_loss(m, va, 128); RESULT.update(val=l)
            with torch.no_grad():
                x = torch.randint(V, (1, 1), device=next(m.parameters()).device)
                for _ in range(300): x = torch.cat([x, torch.multinomial((m(x[:, -128:])[:, -1].float() / .7).softmax(-1), 1)], 1)
            print("Your model writes:\\n" + dec(x[0]))
            assert l <= LIM, f"val loss {l:.3f}, target {LIM}"; return f"val loss {l:.3f}"
        def test_stretch_better():
            "Bonus: 0.08 below the target"
            assert RESULT.get("val", 9) <= LIM - .08, f"val loss {RESULT.get('val', 9):.3f}, bonus at {LIM - .08:.2f}"
        """,
        """
        import time

        class RegularisedGPT(TinyGPT):                       # TinyGPT plus dropout: this corpus is easy to memorise
            def __init__(self, *a, drop=0.2, **k):
                super().__init__(*a, **k)
                self.drop = drop

            def forward(self, x):
                B, T = x.shape
                D = lambda t: F.dropout(t, self.drop, self.training)
                h = D(self.tok(x) + self.pos(torch.arange(T, device=x.device)))
                for l in self.layers:
                    q, k, v = l["qkv"](l["n1"](h)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
                    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                    h = h + D(l["out"](a.transpose(1, 2).reshape(B, T, -1)))
                    h = h + D(l["down"](F.gelu(l["up"](l["n2"](h)))))
                return self.head(self.norm(h))


        def pretrain(train_ids, vocab, seconds):
            t0, budget = time.time(), seconds - 4
            gpu = DEVICE == "cuda"
            dim, layers, batch, peak = (256, 4, 96, 2e-3) if gpu else (96, 3, 16, 3e-3)
            model = RegularisedGPT(vocab, block=128, dim=dim, layers=layers, heads=dim // 32, drop=0.4 if gpu else 0.0).to(DEVICE)
            opt = torch.optim.AdamW(model.parameters(), lr=peak, betas=(0.9, 0.98), weight_decay=0.1)
            cut = len(train_ids) * 19 // 20                  # my own small validation set, taken from the training data
            data, held = train_ids[:cut].to(DEVICE), train_ids[cut:]      # the data lives on the GPU: no waiting
            step, best, keep = 0, 1e9, None
            while (t := (time.time() - t0) / budget) < 1:
                lr = peak * min(1, t / 0.03) * (0.02 + 0.49 * (1 + math.cos(math.pi * t)))   # schedule by the clock
                for g in opt.param_groups: g["lr"] = lr
                ix = torch.randint(len(data) - 129, (batch,), device=DEVICE)
                w = data[ix[:, None] + torch.arange(129, device=DEVICE)]
                with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=gpu):
                    loss = F.cross_entropy(model(w[:, :-1]).flatten(0, 1), w[:, 1:].flatten())
                opt.zero_grad(); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step % 50 == 0: track(step, train=loss.item())
                if step % 200 == 199:
                    now = val_loss(model, held, 128, 5)
                    track(step, held_out=now)
                    if now < best:                           # remember the best version, not the last one
                        best, keep = now, {k: v.clone() for k, v in model.state_dict().items()}
                step += 1
            if keep: model.load_state_dict(keep)
            return model.eval()
        """,
        ["The starter has several beginner mistakes. Compare it with your training-loop autopsy.", "Is your GPU busy, or waiting for data? Keep the whole id tensor on the GPU.", "You are evaluated at 128 characters of context. What are you training on? And watch validation loss: this corpus is small enough to memorise, and a fast GPU gets there within 20 seconds. Hold back a slice of the training data, and keep the best version instead of the last."], timeout=150),
], boss=True),
])
