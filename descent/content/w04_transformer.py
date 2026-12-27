from ..dsl import *

world("transformer", "Transformer", "Build the architecture behind every frontier model, piece by piece.", "Architecture", [
quest("average", "Listen to the past", 14, [
    card("Attention without the magic", """
        Goal: every token should know what came **before** it. The simplest idea: give it the average of all tokens so far.

        That average is a matrix product with a **triangle**. Row 3 says: take a third of each of the first three.

        Attention is the same thing, with learned weights instead of equal ones.""",
        """
        [[1.00, 0.00, 0.00],         token 1 hears itself
         [0.50, 0.50, 0.00],         token 2 hears 1 and 2
         [0.33, 0.33, 0.33]]  @  x   token 3 hears all
        """),
    code("One idea, three spellings", """
        x is (B, T, D). Every function returns (B, T, D): position t holds the average of positions 0 … t.

        - `with_loop(x)`: plain loop over t. Slow, but obviously right
        - `with_triangle(x)`: a lower triangle of ones, each row divided by its sum, times x
        - `with_softmax(x)`: start with scores of **0**, set the future to **−inf**, softmax over each row, times x

        All three must agree. That is how you get from *obviously right* to *fast* without fear.""",
        """
        def with_loop(x):
            out = torch.zeros_like(x)
            for t in range(x.shape[1]):
                out[:, t] = ...
            return out

        def with_triangle(x):
            T = x.shape[1]
            w = torch.ones(T, T).tril()
            ...

        def with_softmax(x):
            T = x.shape[1]
            scores = torch.zeros(T, T)
            ...
        """,
        """
        def _x(): return torch.randn(2, 6, 3)
        def _r(x): return x.cumsum(1) / torch.arange(1, x.shape[1] + 1)[:, None]
        def test_loop():
            "with_loop"
            x = _x(); close(sol.with_loop(x), _r(x))
        def test_triangle():
            "with_triangle"
            x = _x(); close(sol.with_triangle(x), _r(x))
        def test_softmax():
            "with_softmax"
            x = _x(); close(sol.with_softmax(x), _r(x))
        """,
        """
        def with_loop(x):
            out = torch.zeros_like(x)
            for t in range(x.shape[1]):
                out[:, t] = x[:, : t + 1].mean(1)
            return out

        def with_triangle(x):
            T = x.shape[1]
            w = torch.ones(T, T).tril()
            w = w / w.sum(1, keepdim=True)
            return w @ x

        def with_softmax(x):
            T = x.shape[1]
            scores = torch.zeros(T, T)
            scores = scores.masked_fill(torch.ones(T, T).triu(1).bool(), float("-inf"))
            return scores.softmax(-1) @ x
        """, ["The slice up to and including t is `x[:, : t + 1]`.", "`keepdim=True` keeps the sums as a column, so each row gets divided by its own sum.", "`triu(1)` marks everything above the diagonal: the future."], xp=40),
    choice("Why bother with the softmax version, if the triangle does the same?", ["It is faster", "The zeros can be replaced by learned scores, and the weights still sum to 1", "It needs less memory", "It works without a mask"], 1,
        "Put *how well does token t match token s* in place of the zeros and you have attention. −inf becomes exactly 0 after softmax, so the future stays invisible whatever the scores are."),
]),
quest("attention", "Who looks at whom", 18, [
    card("Attention is a soft lookup", """
        Each token sends out a **query** (what am I looking for?), a **key** (what do I offer?) and a **value** (what I hand over).

        Query · key = relevance. Softmax turns relevance into weights. Output = weighted average of values.
        Toggle the mask and the scaling.""", widget="attention",
        code="softmax(Q @ K.T / sqrt(d)) @ V"),
    lab("Why divide by √d?", "Random queries and keys with more and more dimensions, with and without the scaling.",
        "Without scaling, what happens to the attention weights as d grows?", ["They become uniform", "Nothing changes", "They collapse onto a single token", "They become negative"], 2,
        "A dot product of d random terms has std √d. Large logits push softmax into one-hot, where its gradient is nearly zero. Dividing by √d keeps the std at 1 **at the start of training**. What holds after training is a different story: see *The softmax that can say no*.",
        """
        for d in [4, 16, 64, 256, 1024, 4096]:
            q, k = torch.randn(2000, 1, d), torch.randn(2000, 16, d)
            s = (q * k).sum(-1)
            raw, scaled = s.softmax(-1).max(-1).values.mean(), (s / d**0.5).softmax(-1).max(-1).values.mean()
            track(math.log2(d), unscaled=raw, scaled=scaled)
            print(f"d={d:5d}   biggest weight  unscaled {raw:.2f}   scaled {scaled:.2f}")
        """),
    code("Causal attention", """
        Write `attention(q, k, v)` with a causal mask.

        - all inputs: (..., T, D), any number of leading dims
        - position *t* may only look at positions ≤ *t*
        - return `(output, weights)`""",
        """
        def attention(q, k, v):
            ...
            return out, weights
        """,
        """
        def test_match():
            "Matches PyTorch's own attention"
            q, k, v = torch.randn(3, 2, 6, 8).unbind(0) if False else [torch.randn(2, 6, 8) for _ in range(3)]
            close(sol.attention(q, k, v)[0], F.scaled_dot_product_attention(q, k, v, is_causal=True))
        def test_heads():
            "Works with an extra heads dimension"
            q, k, v = [torch.randn(2, 4, 5, 8) for _ in range(3)]; close(sol.attention(q, k, v)[0], F.scaled_dot_product_attention(q, k, v, is_causal=True))
        def test_weights():
            "Weights: rows sum to 1, the future gets exactly 0"
            q = torch.randn(1, 7, 4); w = sol.attention(q, q, q)[1]; close(w.sum(-1), torch.ones(1, 7)); assert (w.triu(1) == 0).all(), "a token can see its future"
        def test_no_leak():
            "Changing the last token leaves earlier outputs untouched"
            x = torch.randn(1, 5, 8); a = sol.attention(x, x, x)[0]; x2 = x.clone(); x2[:, -1] = 99; close(sol.attention(x2, x2, x2)[0][:, :-1], a[:, :-1])
        """,
        """
        def attention(q, k, v):
            T = q.shape[-2]
            scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
            future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
            weights = scores.masked_fill(future, float("-inf")).softmax(-1)
            return weights @ v, weights
        """,
        ["(T, D) @ (D, T) gives a T×T table of scores. Row = who is asking.", "Zeroing weights *after* softmax breaks the sum. What score becomes exactly 0 through softmax?", "`torch.ones(T, T).triu(1)` marks the future."],
        forbid=["scaled_dot_product_attention", "MultiheadAttention"]),
]),
quest("softmax", "The softmax that can say no", 18, [
    card("Two flaws in the textbook version", """
        **It cannot abstain.** Weights must sum to 1, so a head that finds nothing useful still has to read *something*. Models learn a workaround: dump attention on the first token.

        **√d is only right at the start.** It assumes random vectors. In trained heads with normalised Q and K, the best scale barely depends on d.

        Fixes from 2026: a learned **sink logit** (arXiv 2609.22005) and a **constant scale of 16** (arXiv 2612.29209). Most released models still use the old version, so know both."""),
    lab("Nothing to see here", "One query, 32 keys, none of which match. Then one that does. Once with the classic softmax, once with a sink logit.",
        "No key matches. How much attention does the classic softmax hand out in total, and how much the one with a sink at logit 4?",
        ["Both 1.0", "Classic 1.0, sink about 0.4", "Classic about 0, sink about 0", "Classic 0.4, sink 1.0"], 1,
        "The classic one always hands out exactly 1, even for pure noise. With a sink, noise gets 32 / (32 + e⁴) ≈ 0.37 and a real match still gets nearly everything. In a real model the sink logit is learned per head.",
        """
        b = torch.tensor(4.0)                         # sink logit
        for name, scores in {"no match": torch.zeros(32), "one match": torch.cat([torch.tensor([9.0]), torch.zeros(31)])}.items():
            classic = scores.softmax(-1)
            sink = torch.cat([b[None], scores]).softmax(-1)[1:]
            print(f"{name:10s} classic: total {classic.sum():.2f}, top {classic.max():.2f}    sink: total {sink.sum():.2f}, top {sink.max():.2f}")
        """),
    code("Attention with an off switch", """
        Write `attention(q, k, v, b)`, causal, all inputs (B, H, T, D). `b`: (H,), one sink logit per head.

        - normalise q and k to length 1, scale the scores by **16** instead of dividing by √D
        - weight = exp(s) / (exp(b) + Σ exp(s)), summed over the visible positions
        - return `(output, weights)`, weights (B, H, T, T) **without** the sink. Rows sum to less than 1
        - must survive large `b` (say 200)""",
        """
        def attention(q, k, v, b):
            ...
            return out, weights
        """,
        """
        def _q(): return [torch.randn(2, 3, 6, 8) for _ in range(3)]
        def test_value():
            "The weights follow the formula"
            q, k, v = _q(); b = torch.tensor([-1., 0., 3.]); o, w = sol.attention(q, k, v, b); s = 16 * F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).mT; e = s.exp().tril(); r = e / (e.sum(-1, keepdim=True) + b.exp()[:, None, None]); close(w, r, tol=1e-4); close(o, r @ v, tol=1e-4)
        def test_off():
            "A very high sink logit switches the head off, without NaN"
            q, k, v = _q(); o, w = sol.attention(q, k, v, torch.tensor([200., 200., -200.])); assert o.isfinite().all() and w.isfinite().all(), "overflow: exp(200) does not fit. Let softmax do the exponentials"; assert o[:, :2].abs().max() < 1e-6; close(w[:, 2].sum(-1), torch.ones(2, 6), tol=1e-4)
        def test_scale():
            "Vector length does not matter, the future stays hidden"
            q, k, v = _q(); b = torch.zeros(3); close(sol.attention(q * 7, k * .1, v, b)[1], sol.attention(q, k, v, b)[1], tol=1e-4); assert (sol.attention(q, k, v, b)[1].triu(1) == 0).all()
        def test_grad():
            "The sink logit gets a gradient"
            q, k, v = _q(); b = torch.zeros(3, requires_grad=True); sol.attention(q, k, v, b)[0].pow(2).sum().backward(); assert b.grad.abs().min() > 0
        """,
        """
        def attention(q, k, v, b):
            B, H, T, _ = q.shape
            s = 16 * F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)
            future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
            s = s.masked_fill(future, float("-inf"))
            sink = b.view(1, H, 1, 1).expand(B, H, T, 1)
            weights = torch.cat([sink, s], -1).softmax(-1)[..., 1:]
            return weights @ v, weights
        """, ["Think of the sink as one more key with score b and value 0.", "`torch.cat([sink, scores], -1).softmax(-1)`, then drop the sink's column."], forbid=["scaled_dot_product_attention"]),
    choice("You train a 0.6M-parameter model with and without the sink, 3 seeds each. The mean losses differ by 0.004, the seeds by 0.02. What do you report?",
        ["The sink hurts", "The sink helps", "No difference visible at this size. The paper's gains come from 10M to 350M parameters", "The paper is wrong"], 2,
        "That is a real measurement on this app's TinyGPT. A small effect needs many seeds or bigger models. TinyGPT uses the sink by default. Pass `softmax=\"plain\"` to compare yourself."),
]),
quest("heads", "Many eyes", 14, [
    choice("Going from 1 head of size 512 to 8 heads of size 64: how does the number of parameters change?",
        ["8 times more", "Stays the same", "8 times fewer", "64 times more"], 1,
        "Q, K, V and the output are still 512 × 512 matrices. Heads only decide how the 512 numbers are grouped. More patterns, same price."),
    code("Multi-head attention", """
        Write `class MHA(nn.Module)` with `__init__(dim, heads)`:

        - `self.qkv = nn.Linear(dim, 3 * dim, bias=False)`, split into q, k, v in this order
        - `self.proj = nn.Linear(dim, dim, bias=False)`
        - `forward(x)`: (B, T, dim) → (B, T, dim), causal
        - `F.scaled_dot_product_attention` is allowed now. You have earned it""",
        """
        class MHA(nn.Module):
            def __init__(self, dim, heads):
                super().__init__()
                ...

            def forward(self, x):
                ...
        """,
        """
        def _ref(m, x, H):
            B, T, D = x.shape; q, k, v = m.qkv(x).split(D, -1); f = lambda t: t.view(B, T, H, D // H).transpose(1, 2)
            return m.proj(F.scaled_dot_product_attention(f(q), f(k), f(v), is_causal=True).transpose(1, 2).reshape(B, T, D))
        def test_match():
            "Right output for 4 heads"
            m = sol.MHA(32, 4); x = torch.randn(2, 7, 32); close(m(x), _ref(m, x, 4))
        def test_heads_matter():
            "Heads are truly separate (a classic reshape bug mixes them)"
            m = sol.MHA(12, 3); x = torch.randn(3, 5, 12); close(m(x), _ref(m, x, 3))
        def test_params():
            "4 · dim² parameters"
            n = sum(p.numel() for p in sol.MHA(64, 8).parameters()); assert n == 4 * 64 * 64, f"{n}"
        def test_causal():
            "No peeking into the future"
            m = sol.MHA(16, 2); x = torch.randn(1, 6, 16); a = m(x); x[:, 4:] += 1; close(m(x)[:, :4], a[:, :4])
        """,
        """
        class MHA(nn.Module):
            def __init__(self, dim, heads):
                super().__init__()
                self.heads = heads
                self.qkv = nn.Linear(dim, 3 * dim, bias=False)
                self.proj = nn.Linear(dim, dim, bias=False)

            def forward(self, x):
                B, T, D = x.shape
                q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2) for t in self.qkv(x).chunk(3, -1))
                out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                return self.proj(out.transpose(1, 2).reshape(B, T, D))
        """,
        ["Attention works on the last two dims. Heads have to become a batch-like dim in front.", "`view(B, T, H, D/H)` and then swap T and H. `view(B, H, T, D/H)` directly has the right shape and the wrong content.", "Undo the swap before you flatten the heads."], forbid=["MultiheadAttention"]),
]),
quest("rope", "Where am I?", 18, [
    lab("Attention is blind to order", "We shuffle the input of an unmasked attention layer without position information.",
        "How do the outputs change?", ["Completely different values", "The same vectors, shuffled the same way", "Only the first one changes"], 1,
        "Without positions, *dog bites man* equals *man bites dog*. Order has to be injected.",
        """
        x = torch.randn(6, 16)
        perm = torch.randperm(6)
        att = lambda x: (x @ x.T / 4).softmax(-1) @ x
        a, b = att(x), att(x[perm])
        print("permutation:", perm.tolist())
        print("max difference after un-shuffling:", (a[perm] - b).abs().max().item())
        """),
    card("RoPE: rotate, don't add", """
        Take the query and key vector in pairs of numbers. Treat each pair as a point and **rotate** it by position × frequency.

        The dot product of two rotated vectors depends only on the *difference* of their angles, so only on their distance. Fast frequencies encode nearby order, slow ones long range."""),
    code("Rotary embeddings", """
        Write `rope(x, pos, base=10000.0)`:

        - `x`: (..., T, D), D even. `pos`: (T,) positions
        - pairs are (0, 1), (2, 3), …  Pair *i* turns by `pos · base^(−2i/D)`
        - rotation: (a, b) → (a·cos − b·sin, a·sin + b·cos)""",
        """
        def rope(x, pos, base=10000.0):
            ...
        """,
        """
        def test_zero():
            "Position 0 changes nothing"
            x = torch.randn(1, 8); close(sol.rope(x, torch.zeros(1)), x)
        def test_values():
            "Right angles, pairs and direction"
            x = torch.tensor([[1., 0., 0., 1.]]); r = sol.rope(x, torch.tensor([2.]), base=100.); close(r, [[math.cos(2), math.sin(2), -math.sin(.2), math.cos(.2)]])
        def test_norm():
            "Rotation preserves length"
            x = torch.randn(2, 3, 10, 16); close(sol.rope(x, torch.arange(10)).norm(dim=-1), x.norm(dim=-1), tol=1e-3)
        def test_relative():
            "q·k depends only on the distance"
            q, k = torch.randn(1, 32), torch.randn(1, 32); s = lambda a, b: (sol.rope(q, torch.tensor([a])) * sol.rope(k, torch.tensor([b]))).sum()
            close(s(3, 7), s(103, 107), tol=1e-3); assert abs(s(3, 7) - s(3, 20)) > 1e-3, "distance has no effect at all"
        """,
        """
        def rope(x, pos, base=10000.0):
            D = x.shape[-1]
            freq = base ** (-torch.arange(0, D, 2, device=x.device) / D)
            ang = pos.to(x.device)[:, None] * freq              # (T, D/2)
            c, s = ang.cos(), ang.sin()
            a, b = x[..., 0::2], x[..., 1::2]
            return torch.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
        """,
        ["Build a (T, D/2) table of angles: an outer product of positions and frequencies.", "`x[..., 0::2]` and `x[..., 1::2]` are the two halves of each pair. Interleave them again at the end: `stack` on a new last dim, then `flatten`."]),
    choice("RoPE is applied to queries and keys, but not to values. Why?",
        ["To save memory", "Position should steer who attends to whom, not alter the content that is passed on", "Values have an odd dimension", "It would break the causal mask"], 1,
        "Values carry the message. Rotating them would make the same content look different at every position."),
]),
quest("cache", "Fast generation", 18, [
    card("Don't recompute the past", """
        When generating token 501, the keys and values of tokens 1 to 500 have not changed. So keep them: the **KV cache**.

        Compute per new token drops from the whole sequence to one token. The price is memory, and at long context that becomes *the* bottleneck of serving."""),
    number("KV cache size: 32 layers, 8 KV heads of dimension 128, 8192 tokens, 2 bytes per number, batch 1. How many GiB?", 1.0,
        "2 (K and V) × 32 × 8 × 128 × 8192 × 2 bytes = 1,073,741,824 bytes = exactly 1 GiB. Per user. That is why grouped-query attention cuts the number of KV heads.", unit="GiB"),
    code("Attention with a cache", """
        Extend attention to run incrementally.

        `cached_attention(q, k, v, cache)`:
        - q, k, v: (B, H, T_new, D) for the **new** tokens only
        - `cache`: `None` or `(K, V)` from earlier calls
        - return `(out, new_cache)`

        Feeding one token, or chunks of any size, must equal one full causal pass.""",
        """
        def cached_attention(q, k, v, cache=None):
            ...
        """,
        """
        def _full(q, k, v): return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        def _inc(q, k, v, sizes):
            c, outs, i = None, [], 0
            for n in sizes: o, c = sol.cached_attention(q[:, :, i:i+n], k[:, :, i:i+n], v[:, :, i:i+n], c); outs.append(o); i += n
            return torch.cat(outs, 2), c
        def test_full():
            "One big chunk equals normal causal attention"
            q, k, v = [torch.randn(2, 3, 8, 4) for _ in range(3)]; close(_inc(q, k, v, [8])[0], _full(q, k, v))
        def test_one():
            "One token at a time gives the same result"
            q, k, v = [torch.randn(2, 3, 8, 4) for _ in range(3)]; close(_inc(q, k, v, [1] * 8)[0], _full(q, k, v))
        def test_chunks():
            "Uneven chunks: prompt first, then pieces"
            q, k, v = [torch.randn(1, 2, 9, 4) for _ in range(3)]; close(_inc(q, k, v, [5, 1, 3])[0], _full(q, k, v))
        def test_cache():
            "The cache grows along the time dimension"
            q, k, v = [torch.randn(1, 2, 6, 4) for _ in range(3)]; c = _inc(q, k, v, [4, 2])[1]; close(c[0], k); close(c[1], v)
        """,
        """
        def cached_attention(q, k, v, cache=None):
            if cache is not None:
                k = torch.cat([cache[0], k], 2)
                v = torch.cat([cache[1], v], 2)
            new, total = q.shape[2], k.shape[2]
            allowed = torch.ones(new, total, dtype=torch.bool, device=q.device).tril(total - new)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=allowed), (k, v)
        """,
        ["The new keys join the old ones. Queries only exist for new tokens, so the score table is T_new × T_total.", "With several new tokens you still need a mask: new token *i* sees all of the past, plus new tokens up to *i*. Which diagonal does that start at?"]),
]),
quest("loop", "Think in circles", 20, [
    card("Looped transformers", """
        Instead of 24 different layers, run the *same* 6 layers four times. Depth without new parameters. The state gets refined with every round, and hard inputs can get more rounds.

        What the evidence says so far (survey: arXiv 2611.35712): better at **reasoning** per parameter, not at **knowing** more facts. And it saves memory for weights, not computation."""),
    lab("Follow the arrows", "8 boxes, each points to another one. Start at a box and follow the arrows **three** times. Where do you end up? One layer, the same layer looped four times, and four different layers.",
        "Chance is 12 %. Who solves it?",
        ["Nobody", "Only the four different layers", "The four layers and the looped one", "All three"], 2,
        "One layer can look up one arrow and gets stuck around 40 %. The loop solves it with the *same number of weights*, because each round can follow one more arrow. This is what loops are good at: repeating a step of reasoning. On plain text prediction, separate layers usually still win.",
        """
        N, HOPS = 8, 3
        def puzzles(n):
            arrows = torch.rand(n, N, device=DEVICE).argsort(1)
            start = torch.randint(N, (n, 1), device=DEVICE)
            end = start
            for _ in range(HOPS): end = arrows.gather(1, end)
            return arrows, start[:, 0], end[:, 0]

        class Net(nn.Module):
            def __init__(self, layers, rounds, d=128):
                super().__init__()
                self.box, self.arrow, self.start = [nn.Embedding(N, d) for _ in range(3)]
                self.layers = nn.ModuleList(nn.TransformerEncoderLayer(d, 4, 4 * d, 0.0, "gelu", batch_first=True, norm_first=True) for _ in range(layers))
                self.rounds, self.head = rounds, nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N))
            def forward(self, arrows, start):
                h = self.box(torch.arange(N, device=arrows.device)) + self.arrow(arrows)
                h = torch.cat([h, self.start(start)[:, None]], 1)
                for _ in range(self.rounds):               # the same layers, again and again
                    for layer in self.layers: h = layer(h)
                return self.head(h[:, -1])

        steps = 1000
        for name, layers, rounds in [("one", 1, 1), ("looped", 1, 4), ("four", 4, 1)]:
            torch.manual_seed(0)
            m = Net(layers, rounds).to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            for step in range(steps):
                opt.param_groups[0]["lr"] = 1e-3 * min(1, (step + 1) / 100) * (1 - 0.9 * step / steps)
                a, s, y = puzzles(512)
                loss = F.cross_entropy(m(a, s), y)
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 50 == 49:
                    a, s, y = puzzles(2000)
                    with torch.no_grad(): acc = (m(a, s).argmax(-1) == y).float().mean()
                    track(step + 1, **{name: acc})
            print(f"{name:7s} {sum(p.numel() for p in m.parameters()):7,d} parameters   {acc:.0%} right")
        """, timeout=240),
    code("Loop until it settles", """
        Write `loop(core, x, max_rounds, eps=0.0)` → `(h, rounds)`.

        - start with h = 0, then h ← `core(h + x)`. Feeding `x` in every round is called **input injection**: the state cannot forget the question
        - x: (B, D). Every row stops on its own, once ‖h_new − h_old‖ < `eps` · ‖h_new‖. The round that settled still counts, and its result is kept
        - `rounds`: (B,) int, how many rounds each row used""",
        """
        def loop(core, x, max_rounds, eps=0.0):
            ...
            return h, rounds
        """,
        """
        def test_fixed():
            "Without eps every row runs all rounds, with the input fed in each time"
            c = nn.Linear(6, 6); x = torch.randn(3, 6); h = torch.zeros(3, 6)
            for _ in range(5): h = c(h + x)
            o, r = sol.loop(c, x, 5); close(o, h); assert r.tolist() == [5, 5, 5], r
        def test_exit():
            "Rows stop on their own"
            f = lambda z: z * .5
            x = torch.stack([torch.full((4,), 1.), torch.full((4,), 1.)]); o, r = sol.loop(f, x, 50, 1e-2); assert r[0] == r[1] and 5 <= r[0] <= 9, f"rounds {r.tolist()}"
            g = lambda z: torch.cat([z[:, :1] * 0, z[:, :1] * z[:, 1:]], 1)
            k = torch.tensor([[.1, 1.], [.8, 1.]]); o, r = sol.loop(g, k, 100, 1e-3); assert r[0] < r[1] < 100, f"rounds {r.tolist()}: the slower row needs more"; close(o[:, 1], [.1 / .9, .8 / .2], tol=2e-2)
        def test_grad():
            "Gradients flow through every round into the shared weights"
            w = torch.tensor(.5, requires_grad=True); o, _ = sol.loop(lambda z: w * z, torch.ones(1, 1), 3); o.sum().backward(); close(w.grad, torch.tensor(1 + 2 * .5 + 3 * .25))
        def test_stretch_skip():
            "Bonus: settled rows are no longer computed"
            n = []
            def g(z): n.append(len(z)); return torch.cat([z[:, :1] * 0, z[:, :1] * z[:, 1:]], 1)
            _, r = sol.loop(g, torch.tensor([[.1, 1.], [.8, 1.]]), 100, 1e-3); assert sum(n) == r.sum().item(), f"{sum(n)} row-rounds computed, {r.sum().item()} needed"
        """,
        """
        def loop(core, x, max_rounds, eps=0.0):
            h = torch.zeros_like(x)
            rounds = torch.zeros(len(x), dtype=torch.long, device=x.device)
            active = torch.arange(len(x), device=x.device)
            for _ in range(max_rounds):
                new = core(h[active] + x[active])
                change = (new - h[active]).norm(dim=-1)
                rounds[active] += 1
                h = h.index_copy(0, active, new)          # out of place, so autograd is happy
                active = active[change >= eps * new.norm(dim=-1)]
                if not len(active):
                    break
            return h, rounds
        """, ["First write it for a fixed number of rounds. Three lines.", "Keep a list of the rows that are still running. Compute only those.", "Writing into `h` in place can break backward. `index_copy` or `torch.where` returns a new tensor."]),
    number("A 6-layer block runs 4 rounds. Every round keeps its own keys and values. How many times bigger is the KV cache than that of a plain 6-layer model with the same width?", 4,
        "Cache grows with *executed* depth, not with parameters: the loop saves weights, not cache. That is why some looped models share or drop the cache of early rounds.", .001),
]),
quest("block", "One block at a time", 18, [
    card("The two-beat rhythm", """
        A transformer repeats one block. It has two beats:

        - **attention**: tokens talk to each other
        - **MLP**: every token thinks alone, in a wider space

        Both are *added* to the stream instead of replacing it, and both get a normalised copy as input. GPT is this block, stacked.""",
        formula=[("x", "The stream: (B, T, D). Every block reads from it and writes to it."), (" ← x + ", None), ("attention(norm(x))", "What the token heard from the others."), ("     ", None), ("x ← x + ", None), ("mlp(norm(x))", "What the token makes of it, alone.")]),
    code("Block and generator", """
        The last two parts before the boss.

        - `class Block(nn.Module)`: `__init__(dim, heads)`, (B, T, D) → (B, T, D). Pre-norm, two residuals. MLP: width 4·dim, GELU. `F.scaled_dot_product_attention(q, k, v, is_causal=True)` is allowed
        - `generate(model, idx, n, block)`: append n tokens to `idx` (B, T), always the most likely one. The model takes at most `block` tokens, so show it only the **last** ones. No gradients""",
        """
        class Block(nn.Module):
            def __init__(self, dim, heads):
                super().__init__()
                self.heads = heads
                self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
                self.qkv = nn.Linear(dim, 3 * dim)
                self.out = nn.Linear(dim, dim)
                self.mlp = ...

            def attention(self, x):
                B, T, D = x.shape
                q, k, v = self.qkv(x).chunk(3, -1)
                ...

            def forward(self, x):
                ...

        def generate(model, idx, n, block):
            ...
        """,
        """
        def test_shape():
            "Shape stays, the future stays hidden"
            b = sol.Block(16, 4); x = torch.randn(2, 7, 16); y = b(x); assert y.shape == x.shape; x2 = x.clone(); x2[:, 5:] += 1; close(b(x2)[:, :5], y[:, :5])
        def test_mixes():
            "The past gets through"
            b = sol.Block(16, 4); x = torch.randn(1, 7, 16); x2 = x.clone(); x2[:, 0] += torch.randn(16); assert (b(x2)[:, 6] - b(x)[:, 6]).abs().max() > 1e-5, "position 6 does not notice a change at position 0"
        def test_residual():
            "With all weights at 0, the block changes nothing"
            b = sol.Block(16, 4); [nn.init.zeros_(p) for p in b.parameters()]; x = torch.randn(2, 7, 16); close(b(x), x)
        def test_heads():
            "Heads are split correctly"
            b = sol.Block(8, 2); x = torch.randn(1, 5, 8); q, k, v = [t.view(1, 5, 2, 4).transpose(1, 2) for t in b.qkv(b.norm1(x)).chunk(3, -1)]; a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(1, 5, 8); h = x + b.out(a); close(b(x), h + b.mlp(b.norm2(h)))
        def test_generate():
            "Generates, and never shows the model too much"
            seen = []
            def m(i): seen.append(i.shape[1]); return F.one_hot((i + 1) % 10, 10).float()
            r = sol.generate(m, torch.tensor([[3], [8]]), 6, 4); assert r.tolist() == [[3, 4, 5, 6, 7, 8, 9], [8, 9, 0, 1, 2, 3, 4]], r.tolist(); assert max(seen) <= 4, f"the model got {max(seen)} tokens"
        """,
        """
        class Block(nn.Module):
            def __init__(self, dim, heads):
                super().__init__()
                self.heads = heads
                self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
                self.qkv = nn.Linear(dim, 3 * dim)
                self.out = nn.Linear(dim, dim)
                self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

            def attention(self, x):
                B, T, D = x.shape
                q, k, v = self.qkv(x).chunk(3, -1)
                q, k, v = [t.view(B, T, self.heads, -1).transpose(1, 2) for t in (q, k, v)]
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                return self.out(a.transpose(1, 2).reshape(B, T, D))

            def forward(self, x):
                x = x + self.attention(self.norm1(x))
                return x + self.mlp(self.norm2(x))

        @torch.no_grad()
        def generate(model, idx, n, block):
            for _ in range(n):
                logits = model(idx[:, -block:])[:, -1]
                idx = torch.cat([idx, logits.argmax(-1, keepdim=True)], 1)
            return idx
        """, ["Heads: `view(B, T, heads, -1).transpose(1, 2)`. On the way back the same in reverse, with `reshape`.", "`idx[:, -block:]` also works if there are fewer than `block` tokens.", "Only the prediction at the last position counts: `[:, -1]`."], forbid=["TransformerEncoderLayer", "MultiheadAttention", "TinyGPT"]),
]),
quest("count", "Know your model", 10, [
    code("Parameter calculator", """
        Before you train, you calculate. Write `gpt_params(V, T, D, L)` for a GPT-2 style model:

        - token embedding V×D (tied with the output layer) and learned positions T×D
        - per block: two LayerNorms (weight + bias), attention (qkv and proj, **with** biases), MLP D → 4D → D with biases
        - one final LayerNorm""",
        """
        def gpt_params(V, T, D, L):
            ...
        """,
        """
        def test_gpt2():
            "GPT-2 small: 124,439,808"
            n = sol.gpt_params(50257, 1024, 768, 12); assert n == 124439808, f"got {n:,}"
        def test_xl():
            "GPT-2 XL: 1,557,611,200"
            n = sol.gpt_params(50257, 1024, 1600, 48); assert n == 1557611200, f"got {n:,}"
        """,
        """
        def gpt_params(V, T, D, L):
            attn = 4 * D * D + 4 * D            # qkv: 3D(D+1), proj: D(D+1)
            mlp = 8 * D * D + 5 * D             # D(4D)+4D, 4D(D)+D
            norms = 4 * D
            return V * D + T * D + L * (attn + mlp + norms) + 2 * D
        """,
        ["A linear layer from a to b with bias has a·b + b parameters.", "Rule of thumb to check yourself: about 12·D² per block."]),
    number("Rule of thumb: a transformer with 24 layers of width 2048 has about how many million parameters, ignoring embeddings?", 1208, "12 · L · D² = 12 · 24 · 2048² ≈ 1.21 billion.", unit="million", tol=0.03),
    choice("Where do most of the parameters of a standard transformer block live?", ["In the attention matrices", "In LayerNorm", "In the MLP", "In the position embeddings"], 2,
        "MLP: 8D², attention: 4D². Two thirds sit in the MLP."),
]),
quest("boss", "Boss: Build GPT", 40, [
    code("From empty file to language model", """
        Write `class GPT(nn.Module)` with `__init__(vocab, block, dim, layers, heads)` and `forward(idx)`: (B, T) ids → (B, T, vocab) logits.

        Pre-norm blocks, residuals, any position encoding, any T ≤ block. `F.scaled_dot_product_attention` is allowed.

        It will be inspected like a real model: init, causality, position, and learning.""",
        """
        class GPT(nn.Module):
            def __init__(self, vocab, block, dim, layers, heads):
                super().__init__()
                ...

            def forward(self, idx):
                ...
        """,
        """
        def _m(**k): return sol.GPT(**{**dict(vocab=65, block=32, dim=64, layers=3, heads=4), **k})
        def test_shape():
            "Right shape, also for short inputs"
            m = _m(); assert m(torch.randint(65, (2, 32))).shape == (2, 32, 65) and m(torch.randint(65, (1, 5))).shape == (1, 5, 65)
        def test_init():
            "Initial loss is close to ln(vocab)"
            m = _m(); x = torch.randint(65, (16, 32)); y = torch.randint(65, (16, 32)); l = F.cross_entropy(m(x).flatten(0, 1), y.flatten()).item()
            assert abs(l - math.log(65)) < .15, f"loss {l:.2f}, expected about {math.log(65):.2f}. How large are your initial weights?"
            return f"{l:.3f} vs ln 65 = {math.log(65):.3f}"
        def test_causal():
            "The future cannot influence the past"
            m = _m().eval(); x = torch.randint(65, (1, 20)); a = m(x); x2 = x.clone(); x2[0, 10:] = (x2[0, 10:] + 1) % 65; close(m(x2)[:, :10], a[:, :10])
            assert (m(x2)[:, 10:] - a[:, 10:]).abs().max() > 1e-4
        def test_position():
            "Order matters: aab and aba predict differently"
            m = _m().eval(); a, b = m(torch.tensor([[1, 2, 3]]))[0, -1], m(torch.tensor([[2, 1, 3]]))[0, -1]; assert (a - b).abs().max() > 1e-6, "the model is blind to order"
        def test_overfit():
            "Memorises one batch"
            m = _m().to(DEVICE); x = torch.randint(65, (8, 33), device=DEVICE); o = torch.optim.AdamW(m.parameters(), 3e-3)
            for i in range(300):
                l = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); o.zero_grad(); l.backward(); o.step()
            assert l < .15, f"loss after 300 steps: {l:.2f}"
        def test_induction():
            "Learns to copy: after 'A B … A' comes B"
            m = _m(vocab=32, layers=2).to(DEVICE); o = torch.optim.AdamW(m.parameters(), 2e-3)
            for i in range(700):
                h = torch.randint(32, (128, 16), device=DEVICE); x = torch.cat([h, h], 1); l = F.cross_entropy(m(x[:, :-1])[:, 16:].flatten(0, 1), x[:, 17:].flatten()); o.zero_grad(); l.backward(); o.step()
            assert l < .5, f"copy loss {l:.2f} (chance is 3.47)"; return f"copy loss {l:.3f}"
        def test_stretch_tied():
            "Bonus: embedding and output layer share one matrix, residual outputs are scaled down at init"
            m = _m(); n = sum(p.numel() for p in m.parameters()); vs = [p for p in m.parameters() if p.dim() == 2 and 65 in p.shape]; assert len(vs) == 1, "vocab-sized matrices: " + str(len(vs))
            stds = sorted(p.std().item() for p in m.parameters() if p.dim() == 2 and p.std() > 0); assert stds[0] < .7 * stds[-1], "no residual scaling found"
        """,
        """
        class Block(nn.Module):
            def __init__(self, dim, heads):
                super().__init__()
                self.heads = heads
                self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
                self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
                self.up, self.down = nn.Linear(dim, 4 * dim), nn.Linear(4 * dim, dim)

            def forward(self, x):
                B, T, D = x.shape
                q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
                x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
                return x + self.down(F.gelu(self.up(self.n2(x))))


        class GPT(nn.Module):
            def __init__(self, vocab, block, dim, layers, heads):
                super().__init__()
                self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(block, dim)
                self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
                self.norm = nn.LayerNorm(dim)
                for name, p in self.named_parameters():
                    if name.endswith("bias"):
                        nn.init.zeros_(p)
                    elif p.dim() == 2:
                        small = name.endswith(("proj.weight", "down.weight"))
                        nn.init.normal_(p, std=0.02 / (2 * layers) ** 0.5 if small else 0.02)

            def forward(self, idx):
                x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
                for b in self.blocks:
                    x = b(x)
                return self.norm(x) @ self.tok.weight.T      # tied output layer
        """,
        ["Build a Block first and test it alone. x + attention(norm(x)), then x + mlp(norm(x)).", "First loss far above ln(vocab)? `nn.Embedding` starts with std 1. GPT-2 uses 0.02.", "Copying needs two layers and working positions."], timeout=90, forbid=["TinyGPT", "TransformerEncoderLayer", "TransformerEncoder"]),
], boss=True),
])
