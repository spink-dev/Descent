from ..dsl import *

world("language", "Language as data", "From raw text to numbers a model can chew.", "Tokenisation and data", [
quest("bytes", "Text is numbers", 12, [
    card("Three ways to chop text", """
        A model only sees numbers. So text gets chopped into pieces, and each piece gets an id:

        - **words**: short sequences, but endless vocabulary and unknown words
        - **characters**: tiny vocabulary, but very long sequences
        - **bytes**: only 256 pieces, can write *anything*, even emojis

        Real tokenisers start with bytes and glue frequent neighbours together. That comes next.""",
        """
        list("hé".encode("utf-8"))           # [104, 195, 169]    é needs two bytes
        bytes([104, 195, 169]).decode("utf-8")                    # 'hé'
        """),
    number("How many **bytes** does `Zürich` have in UTF-8?", 7, "Six characters, but ü takes two bytes. Emojis take four or more. This is one reason why non-English text costs more tokens.", .001),
    code("Your first tokeniser", """
        Write `class CharTokenizer`:

        - `__init__(text)`: the vocabulary is all different characters of the text, **sorted**. One extra id at the end stands for *unknown*
        - `encode(s)` → list of ids, `decode(ids)` → text. Unknown becomes `�`
        - `vocab_size`: number of ids, including unknown""",
        """
        class CharTokenizer:
            def __init__(self, text):
                chars = sorted(set(text))
                self.to_id = {c: i for i, c in enumerate(chars)}
                ...

            def encode(self, s):
                ...

            def decode(self, ids):
                ...
        """,
        """
        def test_ids():
            "Sorted vocabulary, right size"
            t = sol.CharTokenizer("banana"); assert t.encode("nab") == [2, 0, 1], t.encode("nab"); assert t.vocab_size == 4, t.vocab_size
        def test_round():
            "encode, then decode, gives the text back"
            s = "To be, or not to be: that is the question."; t = sol.CharTokenizer(s); assert t.decode(t.encode(s)) == s
        def test_unknown():
            "Unknown characters do not crash"
            t = sol.CharTokenizer("abc"); assert t.encode("aXc") == [0, 3, 2] and t.decode(t.encode("aXc")) == "a\ufffdc"
        """,
        """
        class CharTokenizer:
            def __init__(self, text):
                chars = sorted(set(text))
                self.to_id = {c: i for i, c in enumerate(chars)}
                self.to_char = chars + ["�"]
                self.vocab_size = len(self.to_char)

            def encode(self, s):
                return [self.to_id.get(c, len(self.to_id)) for c in s]

            def decode(self, ids):
                return "".join(self.to_char[i] for i in ids)
        """, ["`dict.get(key, default)` handles the unknown characters.", "For decoding, a list is enough: the id is the position."], xp=30),
]),
quest("bpe", "Compress the world", 20, [
    card("Byte-pair encoding", """
        Start with characters. Find the most frequent neighbouring pair. Glue it into a new token. Repeat.

        Common words end up as one token, rare ones as several pieces. Step through it.""", widget="bpe"),
    choice("Why did many LLMs struggle to count the r's in *strawberry*?",
        ["The training data had typos", "Attention cannot count", "The model sees a few token ids, not letters", "The word is too rare"], 2,
        "The model receives something like [str][awberry]. Spelling is knowledge it must memorise per token, not something it can look at."),
    code("Train a tokeniser", """
        Write `train_bpe(ids, num_merges)`.

        - `ids`: a list of ints (bytes, 0 to 255)
        - each round: find the most frequent adjacent pair, replace it everywhere (left to right) by a new id: 256, 257, …
        - ties: choose the **smallest** pair (tuple order)
        - stop early if no pair occurs at least twice
        - return `(ids, merges)`, where `merges` maps `(a, b)` → new id""",
        """
        def train_bpe(ids, num_merges):
            ...
            return ids, merges
        """,
        """
        def _b(s): return list(s.encode())
        def test_one():
            "One merge on 'aaabdaaabac'"
            ids, m = sol.train_bpe(_b("aaabdaaabac"), 1); assert m == {(97, 97): 256}, f"merges: {m}"
            assert ids == [256, 97, 98, 100, 256, 97, 98, 97, 99], f"ids: {ids}"
        def test_chain():
            "Later merges can use earlier tokens"
            ids, m = sol.train_bpe(_b("abcabcabc"), 3); assert list(m) == [(97, 98), (256, 99), (257, 257)][:len(m)] and len(m) == 2 or len(m) == 3, f"merges: {m}"
            assert (256, 99) in m
        def test_stop():
            "Stops when nothing repeats, and leaves the input list alone"
            src = _b("abcdef"); ids, m = sol.train_bpe(src, 5); assert m == {} and ids == src and src == _b("abcdef")
        def test_overlap():
            "Overlapping pairs are replaced left to right"
            ids, _ = sol.train_bpe([1, 1, 1], 1); assert ids == [256, 1], f"ids: {ids}"
        def test_real():
            "Real text shrinks by at least 40% after 200 merges"
            t = _b(corpus()[:20000]); ids, m = sol.train_bpe(t, 200); r = len(ids) / len(t); assert len(m) == 200 and r < .6, f"ratio {r:.2f}"; return f"compressed to {r:.0%}"
        """,
        """
        from collections import Counter

        def merge(ids, pair, new):
            out, i = [], 0
            while i < len(ids):
                if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                    out.append(new); i += 2
                else:
                    out.append(ids[i]); i += 1
            return out

        def train_bpe(ids, num_merges):
            ids, merges = list(ids), {}
            for k in range(num_merges):
                counts = Counter(zip(ids, ids[1:]))
                if not counts:
                    break
                pair = min(counts, key=lambda p: (-counts[p], p))
                if counts[pair] < 2:
                    break
                merges[pair] = 256 + k
                ids = merge(ids, pair, 256 + k)
            return ids, merges
        """,
        ["Split it in two: count pairs, and replace one pair. `zip(ids, ids[1:])` gives all neighbours.",
         "Replace with a `while` loop and an index that jumps by 2 after a match.",
         "For the tie rule, minimise the key `(-count, pair)`."]),
    code("Encode and decode", """
        Now use the merges on **new** text.

        - `encode(text, merges)` → ids. Merges must be applied in the order they were learned
        - `decode(ids, merges)` → text. A cut-off UTF-8 sequence must not crash""",
        """
        def encode(text, merges):
            ...

        def decode(ids, merges):
            ...
        """,
        """
        M = {(97, 98): 256, (256, 99): 257, (98, 99): 258}
        def test_order():
            "Earlier merges win"
            assert sol.encode("abc", M) == [257]; assert sol.encode("xbc", M) == [120, 258]
        def test_roundtrip():
            "decode(encode(text)) gives the text back, emoji included"
            for s in ["", "a", "abcabc bc 🦙 naïve", "hello"]: assert sol.decode(sol.encode(s, M), M) == s, repr(s)
        def test_broken():
            "A lonely byte 128 does not crash decode"
            assert isinstance(sol.decode([128], M), str)
        """,
        """
        def encode(text, merges):
            ids = list(text.encode("utf-8"))
            for pair, new in merges.items():        # dicts keep insertion order = learning order
                out, i = [], 0
                while i < len(ids):
                    if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                        out.append(new); i += 2
                    else:
                        out.append(ids[i]); i += 1
                ids = out
            return ids

        def decode(ids, merges):
            table = {i: bytes([i]) for i in range(256)}
            for (a, b), new in merges.items():
                table[new] = table[a] + table[b]
            return b"".join(table[i] for i in ids).decode("utf-8", errors="replace")
        """,
        ["A token is a string of bytes. Build a table id → bytes: a merged token is the bytes of its two parts, joined.", "`bytes.decode` has an `errors` argument."]),
]),
quest("bigram", "The dumbest language model", 14, [
    card("Count, then guess", """
        A bigram model answers: *given this token, how often did each next token follow?*

        No neural net, just a table. Every serious project starts with a baseline this stupid, because it tells you what your fancy model is really worth."""),
    code("Bigram with smoothing", """
        - `fit_bigram(ids, V, alpha)` → (V, V) tensor of probabilities: `P[a, b]` = p(next = b | current = a), with `alpha` added to every count
        - `nll(P, ids)` → average −log p over all transitions in `ids`, as a tensor or float

        `ids` is a 1-D long tensor. No loops.""",
        """
        def fit_bigram(ids, V, alpha=1.0):
            ...

        def nll(P, ids):
            ...
        """,
        """
        def test_counts():
            "Probabilities on a tiny example"
            P = sol.fit_bigram(torch.tensor([0, 1, 0, 1, 1]), 2, 1.); close(P, [[1/4, 3/4], [2/4, 2/4]])
        def test_rows():
            "Every row sums to 1, even for tokens never seen"
            P = sol.fit_bigram(torch.tensor([0, 1, 2]), 5, .5); close(P.sum(1), torch.ones(5))
        def test_nll():
            "Average surprise is right"
            close(sol.nll(torch.tensor([[.5, .5], [.25, .75]]), torch.tensor([0, 1, 0])), -(math.log(.5) + math.log(.25)) / 2)
        def test_real():
            "On real text it beats random guessing by a lot"
            tr, va, V, _ = char_data(); l = float(sol.nll(sol.fit_bigram(tr, V, 1.), va)); assert l < 2.75, f"{l:.3f}"; return f"val loss {l:.3f} vs ln V = {math.log(V):.3f}"
        """,
        """
        def fit_bigram(ids, V, alpha=1.0):
            counts = torch.bincount(ids[:-1] * V + ids[1:], minlength=V * V).view(V, V).float()
            counts += alpha
            return counts / counts.sum(1, keepdim=True)

        def nll(P, ids):
            return -P[ids[:-1], ids[1:]].log().mean()
        """,
        ["Encode each pair (a, b) as one integer, a·V + b. Then this is a histogram.", "`torch.bincount(..., minlength=V*V).view(V, V)`"]),
    number("A model has a validation loss of 2.0 nats per token. What is its perplexity?", 7.389,
        "exp(2.0) ≈ 7.39. The model is as unsure as if it were choosing uniformly between about 7 tokens."),
    choice("Your bigram model has infinite loss on the validation set, without smoothing. Why?",
        ["Overflow in exp", "One pair never appeared in training, so p = 0 and −log 0 = ∞", "The validation set is too small", "Bigrams cannot model spaces"], 1,
        "A single unseen event is enough. Smoothing keeps a little belief for everything you have not seen."),
]),
quest("embed", "Meaning as geometry", 10, [
    choice("What is `nn.Embedding(V, D)` mathematically?",
        ["A hash table", "A nonlinear layer", "A fixed random projection", "A one-hot vector times a (V, D) weight matrix"], 3,
        "Row lookup is one-hot × W, done fast. That is why it can share (*tie*) weights with the output layer, which multiplies by the same matrix transposed."),
    lab("Vectors from company", "We count which words appear near each other in Python's docs and compress the table with SVD. No neural net.",
        "Will words with related meanings be close, although we only counted neighbours?", ["No, you need a neural network", "Yes, often", "Only for identical words"], 1,
        "Words used in similar company get similar vectors. Embeddings in LLMs are a learned, far richer version of the same idea.",
        """
        import re
        words = re.findall(r"[a-z_]{2,}", corpus().lower())
        from collections import Counter
        vocab = [w for w, c in Counter(words).most_common(1500)]
        ix = {w: i for i, w in enumerate(vocab)}
        C = torch.zeros(1500, 1500)
        ids = torch.tensor([ix.get(w, -1) for w in words])
        for off in range(1, 5):                       # window of 4 words
            a, b = ids[:-off], ids[off:]
            ok = (a >= 0) & (b >= 0)
            C.index_put_((a[ok], b[ok]), torch.ones(int(ok.sum())), accumulate=True)
        C = C + C.T
        pmi = (C * C.sum() / (C.sum(0) * C.sum(1)[:, None])).clamp(min=1).log()   # how surprising is this pair?
        U, S, _ = torch.linalg.svd(pmi)
        E = F.normalize(U[:, :64] * S[:64] ** 0.5, dim=1)
        for w in ["integer", "list", "raises", "class", "loop"]:   # try your own words
            sims = E @ E[ix[w]]
            print(f"{w:9s} ->", ", ".join(vocab[i] for i in sims.topk(7).indices[1:]))
        """),
    code("Pack documents", """
        GPUs want full rectangles. Padding wastes compute, so pre-training *packs* documents.

        Write `pack(docs, block, eos)`:
        - `docs`: list of lists of ids. Join them all with `eos` **after every** document
        - cut into rows of `block` tokens, drop the incomplete tail
        - return a (rows, block) long tensor""",
        """
        def pack(docs, block, eos):
            ...
        """,
        """
        def test_simple():
            "Three short docs"
            close(sol.pack([[1, 2], [3], [4, 5, 6]], 4, 0), [[1, 2, 0, 3], [0, 4, 5, 6]])
        def test_tail():
            "Drops the incomplete tail"
            assert sol.pack([[1] * 10], 4, 0).shape == (2, 4)
        def test_empty():
            "Too little data gives zero rows, with the right width"
            r = sol.pack([[1]], 8, 0); assert tuple(r.shape) == (0, 8), f"shape {tuple(r.shape)}"
        def test_dtype():
            "Ids are long integers"
            assert sol.pack([[1, 2, 3]], 2, 0).dtype == torch.long
        def test_stretch_positions():
            "Bonus: doc_ids(packed, eos) numbers the documents per row from 0, so attention can stay inside one document"
            close(sol.doc_ids(torch.tensor([[1, 2, 0, 3], [0, 4, 0, 6]]), 0), [[0, 0, 0, 1], [0, 1, 1, 2]])
        """,
        """
        def pack(docs, block, eos):
            flat = [t for doc in docs for t in (*doc, eos)]
            rows = len(flat) // block
            return torch.tensor(flat[: rows * block], dtype=torch.long).view(rows, block)

        def doc_ids(packed, eos):
            is_eos = (packed == eos).long()
            return is_eos.cumsum(1) - is_eos      # the eos still belongs to its own document
        """,
        ["Flatten first, reshape second.", "What does `torch.tensor([])` have as dtype and shape? Be explicit about both."]),
]),
quest("boss", "Boss: Beat the bigram", 30, [
    code("Counting is all you need", """
        No neural nets. Predict the next character of Python's docs with counting only.

        Write `fit(train_ids, V)` and return a function `predict(ctx)`:
        - `ctx`: (N, 8) long tensor, the last 8 characters
        - returns (N, V) probabilities. Rows sum to 1

        The bigram gets about 2.5 nats. You need **≤ 1.75** on held-out text. 90 seconds.""",
        """
        train_ids, val_ids, V, decode = char_data()


        def fit(train_ids, V):
            ...
            def predict(ctx):
                ...
            return predict


        def score(predict, ids, n=20000):
            pos = torch.randint(8, len(ids), (n,))
            ctx = ids[pos[:, None] + torch.arange(-8, 0)]
            return -predict(ctx)[torch.arange(n), ids[pos]].log().mean().item()

        # print(score(fit(train_ids, V), val_ids))
        """,
        """
        def test_boss():
            "≤ 1.75 nats per character on held-out text"
            tr, va, V, _ = char_data(); p = sol.fit(tr, V); pos = torch.randint(8, len(va), (20000,)); ctx = va[pos[:, None] + torch.arange(-8, 0)]
            P = p(ctx).float().cpu(); assert P.shape == (20000, V), f"shape {tuple(P.shape)}"
            assert (P >= 0).all() and ((P.sum(1) - 1).abs() < 1e-3).all(), "rows are not probability distributions"
            l = -P[torch.arange(20000), va[pos]].log().mean().item(); RESULT["loss"] = l; assert l <= 1.75, f"{l:.3f} nats"; return f"{l:.3f} nats"
        def test_stretch_low():
            "Bonus: ≤ 1.55 nats"
            assert RESULT.get("loss", 9) <= 1.55, f"{RESULT.get('loss', 9):.3f} nats"
        """,
        """
        def fit(train_ids, V):
            tables = {}
            for n in range(1, 9):                                  # contexts of length 1..8
                pows = V ** torch.arange(n)
                keys = (train_ids.unfold(0, n, 1)[:-1] * pows).sum(1)
                pair = keys * V + train_ids[n:] if n < 9 else None
                up, c = pair.unique(return_counts=True)
                uk, inv = (up // V).unique(return_inverse=True)
                total = torch.zeros(len(uk)).index_add_(0, inv, c.float())
                kinds = torch.zeros(len(uk)).index_add_(0, inv, torch.ones(len(up)))
                tables[n] = (pows, up, c.float(), uk, total, kinds)
            uni = torch.bincount(train_ids, minlength=V).float() + 1

            def predict(ctx):
                P = (uni / uni.sum()).expand(len(ctx), V)
                for n, (pows, up, c, uk, total, kinds) in tables.items():
                    k = (ctx[:, -n:] * pows).sum(1)
                    i = torch.searchsorted(uk, k).clamp(max=len(uk) - 1)
                    hit = uk[i] == k
                    pk = k[:, None] * V + torch.arange(V)
                    j = torch.searchsorted(up, pk).clamp(max=len(up) - 1)
                    counts = c[j] * (up[j] == pk)
                    t, u = total[i][:, None], kinds[i][:, None]    # Witten-Bell: trust a context more, the more
                    Pn = (counts + u * P) / (t + u)                # often and the more predictably it was seen
                    P = torch.where(hit[:, None], Pn, P)
                return P
            return predict
        """,
        ["Longer contexts are sharper but often unseen. Do not choose: blend.",
         "Work upwards: start from the 1-character distribution and refine it with 2, 3, 4… characters whenever that context was seen.",
         "Use the shorter-context prediction as the prior: P_n = (counts + λ·P_{n−1}) / (total + λ). What should λ depend on?"], timeout=90),
], boss=True),
])
