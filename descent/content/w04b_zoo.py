from ..dsl import *

world("zoo", "Beyond GPT", "Encoders, translators, search engines, and the library everyone uses.", "Model families and tooling", [
quest("encoder", "Fill in the blank", 14, [
    card("Three families", """
        **Decoder** (GPT, Llama): sees the past, writes. **Encoder** (BERT): sees both sides, understands. **Encoder-decoder** (T5, Whisper): reads one sequence, writes another.

        An encoder cannot learn by predicting the next token, because it already sees it. So you hide tokens and let it guess."""),
    choice("You need to sort 50 million support tickets a day into 12 categories, cheaply. What do you try first?",
        ["A 70B chat model with a good prompt", "A small fine-tuned encoder", "An encoder-decoder with beam search", "A GPT trained from scratch"], 1,
        "One forward pass, no generation, a few hundred MB. Encoders still run most classification and search in production."),
    code("Mask like BERT", """
        Write `mask_tokens(ids, mask_id, vocab, special, p=0.15)` → `(inputs, labels)`.

        - pick each token with probability `p`, but never one where `special` (bool, same shape) is True
        - `labels`: the original id where picked, −100 elsewhere
        - picked tokens become: 80 % `mask_id`, 10 % a random id from `0 … vocab−1`, 10 % unchanged
        - do not modify `ids`""",
        """
        def mask_tokens(ids, mask_id, vocab, special, p=0.15):
            ...
            return inputs, labels
        """,
        """
        def _d(): i = torch.randint(5, 1000, (400, 500)); s = torch.zeros_like(i).bool(); s[:, 0] = True; return i, s
        def test_labels():
            "Labels hold the original id where picked, -100 elsewhere"
            i, s = _d(); c = i.clone(); x, y = sol.mask_tokens(i, 3, 1000, s); assert torch.equal(i, c), "you changed ids in place"; m = y != -100; assert torch.equal(y[m], i[m]) and torch.equal(x[~m], i[~m]), "a token changed without being picked"
        def test_rate():
            "About 15 % picked, special tokens never"
            i, s = _d(); y = sol.mask_tokens(i, 3, 1000, s)[1] != -100; r = y[~s].float().mean().item(); assert abs(r - .15) < .01, f"picked {r:.1%}"; assert not y[s].any(), "a special token was picked"
        def test_split():
            "Of the picked: 80 % mask, 10 % random, 10 % unchanged"
            i, s = _d(); x, y = sol.mask_tokens(i, 3, 1000, s); m = y != -100; a, b = (x[m] == 3).float().mean().item(), (x[m] == i[m]).float().mean().item(); assert abs(a - .8) < .02 and abs(b - .1) < .02, f"mask {a:.1%}, unchanged {b:.1%}, random {1 - a - b:.1%}"
        """,
        """
        def mask_tokens(ids, mask_id, vocab, special, p=0.15):
            picked = (torch.rand(ids.shape) < p) & ~special
            labels = ids.masked_fill(~picked, -100)
            dice = torch.rand(ids.shape)
            inputs = torch.where(picked & (dice < 0.8), mask_id, ids)
            inputs = torch.where(picked & (dice >= 0.9), torch.randint(vocab, ids.shape), inputs)
            return inputs, labels
        """, ["Roll two independent dice per token: one decides *whether*, the other *how*.", "`torch.where(condition, a, b)` builds the result without touching the original."]),
]),
quest("cut", "Three ways to cut a word", 20, [
    card("WordPiece and Unigram", """
        BPE merges the most *frequent* pair. **WordPiece** (BERT) prefers pairs that occur together more than chance: count(ab) / (count(a) · count(b)).

        **Unigram** (T5) goes the other way: start with a huge vocabulary, throw out what is least missed. Each piece has a probability, and the best split is the most probable one."""),
    number("`un` occurs 100 times, `able` 50 times, `unable` side by side 20 times. What is the WordPiece score of the pair, times 1000?", 4, "20 / (100 · 50) = 0.004.", .001),
    code("WordPiece: greedy", """
        Write `wordpiece(word, vocab)` → list of pieces.

        - from the left, always take the **longest** piece in `vocab`
        - every piece except the first carries the prefix `##` in the vocabulary and the output
        - if any position has no match, the **whole word** becomes `["[UNK]"]`""",
        """
        def wordpiece(word, vocab):
            ...
        """,
        """
        def test_basic():
            "Longest match first"
            v = {"h", "hu", "hug", "##g", "##s", "##gs"}; assert sol.wordpiece("hugs", v) == ["hug", "##s"], sol.wordpiece("hugs", v)
        def test_prefix():
            "Inside a word only ## pieces count"
            r = sol.wordpiece("aba", {"a", "b", "##b"}); assert r == ["[UNK]"], r; assert sol.wordpiece("ab", {"a", "ab", "##b"}) == ["ab"]
        def test_greedy():
            "Greedy means: no going back"
            r = sol.wordpiece("abcd", {"abc", "ab", "##cd"}); assert r == ["[UNK]"], f"{r}. After 'abc' there is no '##d'."
        """,
        """
        def wordpiece(word, vocab):
            pieces, start = [], 0
            while start < len(word):
                for end in range(len(word), start, -1):
                    piece = ("##" if start else "") + word[start:end]
                    if piece in vocab:
                        pieces.append(piece)
                        start = end
                        break
                else:
                    return ["[UNK]"]
            return pieces
        """, ["Two loops: the outer one moves the start, the inner one shrinks the end.", "Python's `for … else` runs the else branch when nothing was found."]),
    code("Unigram: the best split", """
        Greedy can get stuck. Find the **most probable** split instead.

        Write `best_split(word, logp)` → `(pieces, score)`.
        - `logp`: dict piece → log-probability. The score is the sum
        - no possible split: return `(None, -inf)`
        - must handle 2,000 characters in well under a second, so trying all splits is out""",
        """
        def best_split(word, logp):
            ...
            return pieces, score
        """,
        """
        def test_basic():
            "Finds the split greedy would miss"
            p, s = sol.best_split("abcd", {"abc": -1., "ab": -2., "cd": -2.}); assert list(p) == ["ab", "cd"] and abs(s + 4) < 1e-6, (p, s)
        def test_brute():
            "Agrees with trying everything"
            import random; r = random.Random(SEED)
            def bf(w, l): return 0. if not w else max([l[w[:i]] + bf(w[i:], l) for i in range(1, len(w) + 1) if w[:i] in l] or [-math.inf])
            for _ in range(60):
                l = {"".join(r.choices("ab", k=r.randint(1, 4))): -r.random() * 5 for _ in range(6)}; w = "".join(r.choices("ab", k=9)); p, s = sol.best_split(w, l); b = bf(w, l)
                assert (p is None and b == s == -math.inf) or ("".join(p) == w and abs(s - b) < 1e-6 and abs(sum(l[x] for x in p) - b) < 1e-6), f"{w}: score {s}, best possible {b}"
        def test_long():
            "2,000 characters, fast"
            import time; t = time.time(); p, s = sol.best_split("ab" * 1000, {"a": -1., "b": -1., "ab": -1.5, "ba": -1.4, "aba": -9.}); assert p and "".join(p) == "ab" * 1000 and abs(s - sum({"a": -1., "b": -1., "ab": -1.5, "ba": -1.4, "aba": -9.}[x] for x in p)) < 1e-3 and s >= -1401 and time.time() - t < 1.5, "too slow"
        """,
        """
        def best_split(word, logp):
            longest = max(map(len, logp), default=0)
            best = [0.0] + [-math.inf] * len(word)     # best[i]: score of the first i characters
            back = [0] * (len(word) + 1)
            for end in range(1, len(word) + 1):
                for start in range(max(0, end - longest), end):
                    s = best[start] + logp.get(word[start:end], -math.inf)
                    if s > best[end]:
                        best[end], back[end] = s, start
            if best[-1] == -math.inf:
                return None, -math.inf
            pieces, end = [], len(word)
            while end:
                pieces.append(word[back[end]:end])
                end = back[end]
            return pieces[::-1], best[-1]
        """, ["If you know the best split of every shorter prefix, the next one is easy.", "This is the Viterbi algorithm: `best[end] = max over start of best[start] + logp[word[start:end]]`.", "Remember for each end where its last piece began, then walk back."]),
]),
quest("spans", "Names in the text", 18, [
    card("Labels on tokens", """
        Finding names is classification per token. **B-PER** begins a person, **I-PER** continues it, **O** is nothing.

        Two traps: labels belong to words but the model sees subwords, and the score counts whole names, not tokens."""),
    code("Grade whole names", """
        Write two functions:

        - `align(word_ids, labels)`: `word_ids` gives the word index per subword (`None` for special tokens). Return one label per subword: the word's label on its **first** subword, −100 everywhere else
        - `entity_f1(pred, gold)`: two lists of tags like `["B-PER", "I-PER", "O"]`. A name counts only if type, start **and** end match. No names at all in both: 1.0

        An `I-X` that does not continue an X starts a new name.""",
        """
        def align(word_ids, labels):
            ...

        def entity_f1(pred, gold):
            ...
        """,
        """
        def test_align():
            "One label per word, on the first subword"
            r = list(sol.align([None, 0, 1, 1, 1, 2, None], [7, 3, 0])); assert r == [-100, 7, 3, -100, -100, 0, -100], r
        def test_f1():
            "A half-found name is a wrong name"
            g = ["B-PER", "I-PER", "O", "B-LOC"]; assert sol.entity_f1(g, g) == 1; f = sol.entity_f1(["B-PER", "O", "O", "B-LOC"], g); assert abs(f - .5) < 1e-6, f"F1 {f}"
        def test_edges():
            "Neighbours, type changes, names at the end, nothing at all"
            assert abs(sol.entity_f1(["B-PER", "I-PER"], ["B-PER", "B-PER"])) < 1e-9; assert sol.entity_f1(["I-LOC", "I-LOC"], ["B-LOC", "I-LOC"]) == 1; assert abs(sol.entity_f1(["B-PER", "I-LOC"], ["B-PER", "B-LOC"]) - 1) < 1e-9; assert sol.entity_f1(["O"], ["O"]) == 1 and sol.entity_f1(["O"], ["B-PER"]) == 0
        """,
        """
        def align(word_ids, labels):
            return [-100 if w is None or (i and word_ids[i - 1] == w) else labels[w] for i, w in enumerate(word_ids)]

        def entities(tags):
            found, kind, start = set(), None, 0
            for i, t in enumerate([*tags, "O"]):
                if kind and t != f"I-{kind}":
                    found.add((kind, start, i))
                    kind = None
                if t != "O" and kind is None:
                    kind, start = t[2:], i
            return found

        def entity_f1(pred, gold):
            p, g = entities(pred), entities(gold)
            return 2 * len(p & g) / (len(p) + len(g)) if p or g else 1.0
        """, ["Turn tags into a set of `(type, start, end)`. Then F1 is set arithmetic.", "F1 = 2 · hits / (predicted + true).", "Append an extra `O` so a name at the very end is closed too."]),
    code("Point at the answer", """
        Extractive question answering: the model gives every token a start score and an end score. The answer is a span.

        Write `best_span(start, end, context, max_len)` → `(i, j)`, both inclusive.
        - maximise `start[i] + end[j]` with i ≤ j and at most `max_len` tokens
        - both ends must lie where `context` (bool) is True, not in the question
        - tensors of length T. No Python loops""",
        """
        def best_span(start, end, context, max_len):
            ...
        """,
        """
        def test_brute():
            "Agrees with trying every span"
            for _ in range(40):
                s, e, c = torch.randn(14), torch.randn(14), torch.rand(14) > .4; c[5] = True; L = int(torch.randint(1, 6, (1,))); i, j = map(int, sol.best_span(s, e, c, L))
                b = max((s[a] + e[z]).item() for a in range(14) for z in range(a, min(14, a + L)) if c[a] and c[z]); assert i <= j < i + L and c[i] and c[j], f"invalid span ({i}, {j})"; assert abs((s[i] + e[j]).item() - b) < 1e-5, "a better span exists"
        """,
        """
        def best_span(start, end, context, max_len):
            T = len(start)
            score = start[:, None] + end[None, :]
            ok = torch.ones(T, T, dtype=torch.bool, device=start.device).triu().tril(max_len - 1)
            ok = ok & context[:, None] & context[None, :]
            return divmod(score.masked_fill(~ok, float("-inf")).argmax().item(), T)
        """, ["Build a T×T table: row = start, column = end.", "`triu()` removes end < start. `tril(max_len - 1)` removes spans that are too long."], forbid=["for ", "while "]),
]),
quest("translate", "Read one, write another", 16, [
    choice("In a translation model, the decoder uses **cross-attention**. Where do Q, K and V come from?",
        ["All from the decoder", "Q from the decoder, K and V from the encoder", "Q from the encoder, K and V from the decoder", "All from the encoder"], 1,
        "The writer asks (Q), the source text answers (K, V). No causal mask here: the whole source is known."),
    code("Beam search", """
        Greedy takes the best next token and can regret it. Beam search keeps several candidates.

        Write `beam_search(step, eos, width, max_len, alpha=1.0)` → `(tokens, score)`.
        - `step(prefix)`: tuple of tokens → 1-D tensor of log-probs. Start with `()`
        - each round: extend every live beam by every token, keep the `width` best by summed log-prob. Those that end in `eos` are finished and leave
        - stop when no beam lives or `max_len` tokens are written. Then live beams count as finished
        - score = sum / length**alpha (`eos` counts). Return the best finished one, `tokens` as a list""",
        """
        def beam_search(step, eos, width, max_len, alpha=1.0):
            ...
            return tokens, score
        """,
        """
        def _lm(seed, V=4):
            def step(p):
                g = torch.Generator().manual_seed(hash((seed, *p)) % 2**31); return (2 * torch.randn(V, generator=g)).log_softmax(-1)
            return step
        def _all(step, eos, n, alpha, V=4):
            best = (-math.inf, None); stack = [((), 0.)]
            while stack:
                p, s = stack.pop()
                if p and (p[-1] == eos or len(p) == n): best = max(best, (s / len(p) ** alpha, p)); continue
                stack += [((*p, t), s + x) for t, x in enumerate(step(p).tolist())]
            return best
        def test_trap():
            "Finds the path greedy misses"
            T = {(): [.6, .4, 0], (0,): [.35, .35, .3], (1,): [.02, .03, .95]}; f = lambda p: torch.tensor(T.get(tuple(p), [.4, .3, .3])).clamp(min=1e-9).log(); t, s = sol.beam_search(f, 2, 2, 2, 0.); assert list(t) == [1, 2], t; t1, _ = sol.beam_search(f, 2, 1, 2, 0.); assert t1[0] == 0, "width 1 must behave like greedy"
        def test_exact():
            "With a huge width it finds the true optimum"
            for k in range(6): f = _lm(SEED * 10 + k); s, p = _all(f, 0, 4, 1.); t, r = sol.beam_search(f, 0, 300, 4, 1.); assert tuple(t) == p and abs(float(r) - s) < 1e-4, f"yours {t} {float(r):.3f}, best {p} {s:.3f}"
        def test_length():
            "alpha = 0 prefers shorter outputs than alpha = 1"
            a = sum(len(sol.beam_search(_lm(k), 0, 300, 4, 0.)[0]) for k in range(12)); b = sum(len(sol.beam_search(_lm(k), 0, 300, 4, 1.)[0]) for k in range(12)); assert a < b, f"{a} vs {b} tokens"
        """,
        """
        def beam_search(step, eos, width, max_len, alpha=1.0):
            live, done = [((), 0.0)], []
            for _ in range(max_len):
                options = [((*p, t), s + lp) for p, s in live for t, lp in enumerate(step(p).tolist())]
                options = sorted(options, key=lambda o: -o[1])[:width]
                done += [o for o in options if o[0][-1] == eos]
                live = [o for o in options if o[0][-1] != eos]
                if not live:
                    break
            tokens, total = max(done + live, key=lambda o: o[1] / len(o[0]) ** alpha)
            return list(tokens), total / len(tokens) ** alpha
        """, ["Keep two lists: `live` and `done`. An entry is `(tokens, summed log-prob)`.", "Rank by the plain sum while searching. Divide by the length only at the end."]),
    choice("Your summariser has a high ROUGE score, but readers complain about wrong facts. How does that fit?",
        ["ROUGE was computed wrongly", "ROUGE and BLEU count overlapping words, not truth", "Readers are biased", "The beam was too wide"], 1,
        "*Profit rose* and *profit fell* overlap by half. Use overlap metrics as a smoke test, and check facts separately."),
]),
quest("search", "Find it by meaning", 14, [
    card("Text to point, question to neighbour", """
        An embedding model turns text into a vector. Search = nearest neighbours. This is the R in **RAG**: fetch passages, then let the LLM read them.

        Training: matching pairs pull together, everything else in the batch pushes apart."""),
    code("Train and search", """
        Write two functions:

        - `info_nce(a, b, t=0.05)`: `a[i]` and `b[i]` (both (N, D)) belong together, all other pairs do not. Cosine similarity / `t`, cross-entropy in **both** directions, averaged
        - `search(query, docs, k)`: (Q, D), (N, D) → indices (Q, k) of the most similar documents by cosine, best first""",
        """
        def info_nce(a, b, t=0.05):
            ...

        def search(query, docs, k):
            ...
        """,
        """
        def test_value():
            "The loss has the right value, in both directions"
            a, b = torch.randn(6, 8), torch.randn(6, 8); s = F.cosine_similarity(a[:, None], b[None], dim=-1) / .05; e = -(s.diag() - s.logsumexp(1)).mean() / 2 - (s.diag() - s.logsumexp(0)).mean() / 2; close(sol.info_nce(a, b), e, tol=1e-3)
        def test_scale():
            "Vector length does not matter"
            a, b = torch.randn(5, 8), torch.randn(5, 8); close(sol.info_nce(a * 9, b), sol.info_nce(a, b), tol=1e-3); d = torch.eye(4) * torch.tensor([[1.], [50.], [1.], [1.]]) + .1; assert sol.search(torch.eye(4), d, 1)[:, 0].tolist() == [0, 1, 2, 3], "a long document wins by length alone"
        def test_learn():
            "Training with your loss makes search work"
            z = torch.randn(300, 8); X, Y = z @ torch.randn(8, 32) + .3 * torch.randn(300, 32), z @ torch.randn(8, 32) + .3 * torch.randn(300, 32); f, g = nn.Linear(32, 16), nn.Linear(32, 16); o = torch.optim.Adam([*f.parameters(), *g.parameters()], 1e-2)
            for i in range(200): j = torch.randint(200, (64,)).unique(); l = sol.info_nce(f(X[j]), g(Y[j])); o.zero_grad(); l.backward(); o.step()
            h = (sol.search(f(X[200:]), g(Y[200:]), 3) == torch.arange(100)[:, None]).any(1).float().mean().item(); assert h > .6, f"right document in the top 3: {h:.0%}, chance is 3%"; return f"right document in the top 3: {h:.0%}"
        """,
        """
        def info_nce(a, b, t=0.05):
            sim = F.normalize(a, dim=-1) @ F.normalize(b, dim=-1).T / t
            target = torch.arange(len(a), device=a.device)
            return (F.cross_entropy(sim, target) + F.cross_entropy(sim.T, target)) / 2

        def search(query, docs, k):
            sim = F.normalize(query, dim=-1) @ F.normalize(docs, dim=-1).T
            return sim.topk(k, dim=-1).indices
        """, ["After normalising, a matrix product *is* the table of cosines.", "Row i should pick column i. That is a classification with N classes."]),
    choice("Your RAG system answers wrongly. The right passage is **not** among the retrieved ones. What do you fix?",
        ["The LLM: take a bigger one", "The prompt", "Retrieval: chunking, embeddings, k", "The temperature"], 2,
        "Always measure retrieval on its own first. No LLM can read a passage it never got."),
]),
quest("library", "The library everyone uses", 20, [
    card("What Hugging Face gives you", """
        `transformers` holds the architectures, `datasets` the data, the **Hub** the weights. You know what is inside now. What is left are the seams: padding, masks, formats.

        Everything here runs offline with small random models. With real weights only one line changes.""",
        code='model = AutoModelForCausalLM.from_pretrained("name/of-model")'),
    code("Blocks from documents", """
        Write `make_blocks(ds, encode, block, eos)`.

        - `ds`: a `datasets.Dataset` with a column `text`. `encode(text)` → list of ids
        - return a Dataset with **only** the column `input_ids`: all documents joined, `eos` after each, cut into rows of exactly `block`. Drop the incomplete rest
        - use `ds.map(..., batched=True)`. `ds` has under 1,000 rows, so it is one batch""",
        """
        def make_blocks(ds, encode, block, eos):
            ...
        """,
        """
        def _ds():
            import datasets; datasets.disable_progress_bars(); return datasets.Dataset.from_dict({"text": ["abc", "", "defgh", "ij"], "id": [1, 2, 3, 4]})
        def test_blocks():
            "Documents joined, eos after each, equal rows"
            r = sol.make_blocks(_ds(), lambda s: [ord(c) for c in s], 4, 0); e = [97, 98, 99, 0, 0, 100, 101, 102, 103, 104, 0, 105, 106, 0][:12]; assert r.column_names == ["input_ids"], f"columns: {r.column_names}"; got = [list(x) for x in r["input_ids"]]; assert got == [e[i:i + 4] for i in (0, 4, 8)], got
        """,
        """
        def make_blocks(ds, encode, block, eos):
            def pack(batch):
                ids = [t for text in batch["text"] for t in [*encode(text), eos]]
                return {"input_ids": [ids[i:i + block] for i in range(0, len(ids) - block + 1, block)]}
            return ds.map(pack, batched=True, remove_columns=ds.column_names)
        """, ["With `batched=True` your function gets a dict of lists and may return a different number of rows.", "That only works if the old columns go away: `remove_columns`."]),
    code("Padding that changes answers", """
        A batch needs equal lengths, so short prompts get padding. Done wrong, the *same* prompt answers differently inside a batch.

        Write `generate_batch(model, prompts, n, pad)`.
        - `model`: a real `LlamaForCausalLM`. `prompts`: lists of ids of different lengths
        - greedy, `n` new tokens each. Return a list of lists with only the **new** tokens
        - one batched `model.generate` call. The result must equal running each prompt alone""",
        """
        def generate_batch(model, prompts, n, pad):
            ...
        """,
        """
        def _m():
            from transformers import LlamaConfig, LlamaForCausalLM
            return LlamaForCausalLM(LlamaConfig(vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, bos_token_id=None, eos_token_id=None, pad_token_id=None, initializer_range=.3)).double().eval()
        def test_same():
            "Batched answers equal single answers"
            m = _m(); P = [[5, 6, 7, 8, 9, 10], [11], [12, 13, 14]]
            def one(p):
                x = torch.tensor([p])
                with torch.no_grad():
                    for _ in range(8): x = torch.cat([x, m(x).logits[:, -1:].argmax(-1)], 1)
                return x[0, len(p):].tolist()
            r = [list(map(int, x)) for x in sol.generate_batch(m, P, 8, 0)]; e = [one(p) for p in P]; assert len(r) == 3 and all(len(x) == 8 for x in r), "return only the 8 new tokens per prompt"
            bad = [i for i in range(3) if r[i] != e[i]]; assert not bad, f"prompt {bad[0]} answers differently in a batch. Which side is the padding on, and does the model know about it?"
        def test_once():
            "One generate call for the whole batch"
            m = _m(); k = []; g = m.generate; m.generate = lambda *a, **q: (k.append(1), g(*a, **q))[1]; sol.generate_batch(m, [[1, 2], [3]], 2, 0); assert len(k) == 1, f"{len(k)} calls"
        """,
        """
        def generate_batch(model, prompts, n, pad):
            longest = max(map(len, prompts))
            ids = torch.tensor([[pad] * (longest - len(p)) + p for p in prompts], device=model.device)
            mask = torch.tensor([[0] * (longest - len(p)) + [1] * len(p) for p in prompts], device=model.device)
            out = model.generate(ids, attention_mask=mask, max_new_tokens=n, do_sample=False, pad_token_id=pad)
            return out[:, longest:].tolist()
        """, ["Generation continues from the **last** column. What stands there if you pad on the right?", "The model cannot tell padding from content. `attention_mask` tells it."]),
    choice("You publish a fine-tuned model. What must the model card say so that others can use it responsibly?",
        ["Only the benchmark scores", "Base model, data, intended use, limits, evaluation, licence", "Your hardware", "Nothing, the weights speak for themselves"], 1,
        "Weights without provenance are unusable: nobody knows the licence, the template or where it fails. Prefer `safetensors` too: pickle files can run code when loaded."),
]),
quest("boss", "Boss: Move the brain", 45, [
    code("Port the weights", """
        Your lab's own model must run in the standard library. Same weights, same outputs.

        Write `port(old)` → a `transformers.LlamaForCausalLM` that gives the **same logits** as `old`.
        - the full source of the old model is in the editor. Read it closely: three things are laid out differently
        - `old.cfg`: dict with `vocab, dim, heads, layers, hidden`
        - useful: `LlamaConfig`, `model.state_dict()`, `load_state_dict(..., strict=True)`

        Shapes that fit prove nothing. Wrong logits with right shapes are the normal state of a port.""",
        """
        from transformers import LlamaConfig, LlamaForCausalLM

        # ---- the old model, for reading (the tests use the same code) ----
        class RMS(nn.Module):
            def __init__(self, d): super().__init__(); self.g = nn.Parameter(torch.ones(d))
            def forward(self, x): return self.g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()

        def rope(x):                                   # x: (B, H, T, d)
            d, T = x.shape[-1], x.shape[-2]
            angle = torch.arange(T)[:, None] * 10000.0 ** (-torch.arange(0, d, 2) / d)
            a, b = x[..., 0::2], x[..., 1::2]          # neighbours form a pair
            return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).flatten(-2)

        class Block(nn.Module):
            def __init__(self, c):
                super().__init__(); D = c["dim"]; self.h = c["heads"]
                self.n1, self.n2 = RMS(D), RMS(D)
                self.kqv, self.out = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False)
                self.wide, self.back = nn.Linear(D, 2 * c["hidden"], bias=False), nn.Linear(c["hidden"], D, bias=False)
            def forward(self, x):
                B, T, D = x.shape
                k, q, v = [t.view(B, T, self.h, -1).transpose(1, 2) for t in self.kqv(self.n1(x)).chunk(3, -1)]
                a = F.scaled_dot_product_attention(rope(q), rope(k), v, is_causal=True)
                x = x + self.out(a.transpose(1, 2).reshape(B, T, D))
                value, gate = self.wide(self.n2(x)).chunk(2, -1)
                return x + self.back(value * F.silu(gate))

        class Old(nn.Module):
            def __init__(self, c):
                super().__init__(); self.cfg = c
                self.emb = nn.Embedding(c["vocab"], c["dim"])
                self.blocks = nn.ModuleList(Block(c) for _ in range(c["layers"]))
                self.norm = RMS(c["dim"])
            def forward(self, ids):
                x = self.emb(ids)
                for b in self.blocks: x = b(x)
                return self.norm(x) @ self.emb.weight.T
        # -------------------------------------------------------------------

        def port(old):
            ...
            return new
        """,
        """
        class _RMS(nn.Module):
            def __init__(self, d): super().__init__(); self.g = nn.Parameter(torch.rand(d) + .5)
            def forward(self, x): return self.g * x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()
        def _rope(x):
            d, T = x.shape[-1], x.shape[-2]; angle = torch.arange(T)[:, None] * 10000.0 ** (-torch.arange(0, d, 2) / d); a, b = x[..., 0::2], x[..., 1::2]
            return torch.stack([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], -1).flatten(-2)
        class _B(nn.Module):
            def __init__(self, c):
                super().__init__(); D = c["dim"]; self.h = c["heads"]; self.n1, self.n2 = _RMS(D), _RMS(D); self.kqv, self.out = nn.Linear(D, 3 * D, bias=False), nn.Linear(D, D, bias=False); self.wide, self.back = nn.Linear(D, 2 * c["hidden"], bias=False), nn.Linear(c["hidden"], D, bias=False)
            def forward(self, x):
                B, T, D = x.shape; k, q, v = [t.view(B, T, self.h, -1).transpose(1, 2) for t in self.kqv(self.n1(x)).chunk(3, -1)]; a = F.scaled_dot_product_attention(_rope(q), _rope(k), v, is_causal=True); x = x + self.out(a.transpose(1, 2).reshape(B, T, D)); w, g = self.wide(self.n2(x)).chunk(2, -1); return x + self.back(w * F.silu(g))
        class _Old(nn.Module):
            def __init__(self, c): super().__init__(); self.cfg = c; self.emb = nn.Embedding(c["vocab"], c["dim"]); self.blocks = nn.ModuleList(_B(c) for _ in range(c["layers"])); self.norm = _RMS(c["dim"])
            def forward(self, i):
                x = self.emb(i)
                for b in self.blocks: x = b(x)
                return self.norm(x) @ self.emb.weight.T
        @torch.no_grad()
        def _gap(c, T):
            o = _Old(c); [p.mul_(4) for n, p in o.named_parameters() if "kqv" in n]; n = sol.port(o).eval(); x = torch.randint(c["vocab"], (3, T)); return (n(x).logits - o(x)).abs().max().item(), o, n
        def test_first():
            "First token: weights and feed-forward are right"
            g = _gap(dict(vocab=50, dim=32, heads=4, layers=2, hidden=48), 1)[0]; assert g < 1e-3, f"largest logit difference {g:.3f}. Position 0 does not involve RoPE, so look at the chunks and the gate"
        def test_all():
            "All positions: same logits"
            g = _gap(dict(vocab=50, dim=32, heads=4, layers=2, hidden=48), 20)[0]; assert g < 1e-2, f"largest logit difference {g:.3f}. If only the first position fits, compare how both libraries pair up dimensions in RoPE"; return f"largest difference {g:.1e}"
        def test_other():
            "Works for other sizes too"
            g = _gap(dict(vocab=70, dim=48, heads=3, layers=3, hidden=40), 12)[0]; assert g < 1e-2, f"largest logit difference {g:.3f}"
        def test_stretch_generate():
            "Bonus: the old model stays untouched, and the port generates the same text"
            c = dict(vocab=50, dim=32, heads=4, layers=2, hidden=48); _, o, n = _gap(c, 5); x = torch.randint(50, (1, 5)); n.generation_config.eos_token_id = None
            with torch.no_grad(): n.get_input_embeddings().weight.add_(0); y = n.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=10, do_sample=False, pad_token_id=0)
            z = x
            for _ in range(10): z = torch.cat([z, o(z)[:, -1:].argmax(-1)], 1)
            assert torch.equal(y, z), "different text"; w = o.emb.weight.clone(); torch.no_grad().__enter__(); n.get_input_embeddings().weight.zero_(); assert torch.equal(o.emb.weight, w), "both models share memory: changing one changes the other"
        """,
        """
        from transformers import LlamaConfig, LlamaForCausalLM

        def port(old):
            c = old.cfg
            D, H = c["dim"], c["heads"]
            new = LlamaForCausalLM(LlamaConfig(
                vocab_size=c["vocab"], hidden_size=D, intermediate_size=c["hidden"], num_hidden_layers=c["layers"],
                num_attention_heads=H, num_key_value_heads=H, rms_norm_eps=1e-6, tie_word_embeddings=True,
                bos_token_id=None, eos_token_id=None))

            def halves(w):      # neighbours (0,1),(2,3)... -> first half, second half
                return w.view(H, D // H // 2, 2, D).transpose(1, 2).reshape(D, D)

            s = {"model.embed_tokens.weight": old.emb.weight, "lm_head.weight": old.emb.weight, "model.norm.weight": old.norm.g}
            for i, b in enumerate(old.blocks):
                p = f"model.layers.{i}."
                k, q, v = b.kqv.weight.chunk(3)
                value, gate = b.wide.weight.chunk(2)
                s |= {p + "self_attn.q_proj.weight": halves(q), p + "self_attn.k_proj.weight": halves(k),
                      p + "self_attn.v_proj.weight": v, p + "self_attn.o_proj.weight": b.out.weight,
                      p + "mlp.up_proj.weight": value, p + "mlp.gate_proj.weight": gate, p + "mlp.down_proj.weight": b.back.weight,
                      p + "input_layernorm.weight": b.n1.g, p + "post_attention_layernorm.weight": b.n2.g}
            new.load_state_dict({k: v.detach().clone() for k, v in s.items()}, strict=True)
            return new
        """, ["Print `new.state_dict().keys()` and write down which old tensor belongs to which name. `nn.Linear` stores (out, in), so chunk along dimension 0.",
              "Two of the three traps are in the order of a `chunk`. The third is in `rope`.",
              "Llama pairs dimension j with j + d/2. The old model pairs 2j with 2j + 1. Reorder the *rows* of Q and K inside each head."]),
], boss=True),
])
