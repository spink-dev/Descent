from ..dsl import *

world("efficiency", "Efficiency", "MoE, quantization, speculative decoding, parallelism: frontier quality at a price you can pay.", "Efficiency and systems", [
quest("quant", "Fewer bits", 20, [
    card("Quantization is a ruler", """
        Replace 16-bit numbers by small integers plus one **scale**: `w ≈ scale · q`, with q in −7…7 for 4 bits.

        The scale is the spacing on your ruler. One huge outlier stretches the ruler, and all the small weights round to zero. That is why you use **one ruler per row**, not one for the whole matrix."""),
    number("A 70-billion-parameter model in 4-bit. How many GB do the weights take, ignoring scales?", 35, "70·10⁹ × 0.5 bytes = 35 GB, instead of 140 GB in 16-bit.", unit="GB"),
    lab("One outlier", "A 256 × 256 matrix with normal weights, and a single weight set to 50. Quantized to 4 and 8 bits, with one scale for all or one per row.",
        "4 bits, one scale for the whole matrix: what remains of the normal weights?", ["Almost all of them become 0", "Rounding error of a few percent", "Exactly the same values"], 0,
        "The scale becomes 50/7 ≈ 7, so every weight below 3.5 rounds to zero. Per row, the damage stays in one row. Real activations have exactly such outliers, which is what methods like LLM.int8(), SmoothQuant and AWQ deal with.",
        """
        W = torch.randn(256, 256); W[3, 7] = 50.0
        def quant(W, bits, per_row):
            top = 2 ** (bits - 1) - 1
            scale = (W.abs().amax(1, keepdim=True) if per_row else W.abs().max()) / top
            return (W / scale).round().clamp(-top, top) * scale
        for bits in (4, 8):
            for per_row in (False, True):
                Q = quant(W, bits, per_row)
                err = ((Q - W).norm() / W.norm()).item()
                print(f"{bits} bit  {'per row   ' if per_row else 'per matrix'}  zeros {(Q == 0).float().mean():.0%}   relative error {err:.3f}")
        """),
    code("Quantize, per row", """
        - `quantize(W, bits)` → `(q, scale)`: symmetric, per row. `q` is int8 in −(2^(bits−1)−1) … +(2^(bits−1)−1), `scale` is (rows, 1)
        - `dequantize(q, scale)` → float matrix
        - a row of zeros must not give NaN""",
        """
        def quantize(W, bits=8):
            ...
            return q, scale

        def dequantize(q, scale):
            ...
        """,
        """
        def test_range():
            "Integers in the right range, stored as int8"
            for b in (8, 4, 2):
                q, s = sol.quantize(torch.randn(10, 50) * 3, b); assert q.dtype == torch.int8, q.dtype; assert q.abs().max() == 2 ** (b - 1) - 1, f"{b} bits: largest |q| is {q.abs().max()}"; assert s.shape == (10, 1), tuple(s.shape)
        def test_error():
            "Error is at most half a step, everywhere"
            W = torch.randn(20, 64) * torch.logspace(-3, 3, 20)[:, None]; q, s = sol.quantize(W, 4); assert ((sol.dequantize(q, s) - W).abs() <= s / 2 * 1.001).all()
        def test_zero():
            "A row of zeros stays zero"
            W = torch.randn(3, 8); W[1] = 0; R = sol.dequantize(*sol.quantize(W, 4)); assert R.isfinite().all() and (R[1] == 0).all()
        def test_stretch_ste():
            "Bonus: fake_quant(W, bits) quantizes going forward but lets the gradient straight through (as in QAT)"
            W = torch.randn(4, 8, requires_grad=True); y = sol.fake_quant(W, 4); close(y, sol.dequantize(*sol.quantize(W.detach(), 4))); c = torch.randn(4, 8); (y * c).sum().backward(); close(W.grad, c)
        """,
        """
        def quantize(W, bits=8):
            top = 2 ** (bits - 1) - 1
            scale = W.abs().amax(1, keepdim=True) / top
            scale = torch.where(scale == 0, 1.0, scale)
            return (W / scale).round().clamp(-top, top).to(torch.int8), scale

        def dequantize(q, scale):
            return q.to(scale.dtype) * scale

        def fake_quant(W, bits):
            Q = dequantize(*quantize(W.detach(), bits))
            return W + (Q - W).detach()          # value of Q, gradient of W
        """, ["The largest absolute value of each row must land on the largest integer.", "Rounding has gradient 0. For the bonus, write Q as W plus a correction the tape does not see."]),
]),
quest("moe", "Mixture of experts", 24, [
    card("Many specialists, few at work", """
        Instead of one large MLP: many smaller **experts** and a **router** that sends each token to the best k of them.

        Lots of knowledge in total, little compute per token. Many frontier models are built like this. The price: all experts must sit in memory, and the router must be kept from always choosing the same ones."""),
    number("An MoE model has 60 experts per layer with 0.5 billion parameters each (summed over all layers), 4 active per token, plus 10 billion shared parameters. How many billions are **active** per token?", 12, "10 + 4 · 0.5 = 12 billion active, out of 40 billion in total. Compute scales with active, memory with total.", unit="billion"),
    code("Build an MoE layer", """
        Write `class MoE(nn.Module)` with `__init__(dim, hidden, experts, k)`:

        - `self.router = nn.Linear(dim, experts, bias=False)`
        - `self.experts = nn.ModuleList(...)`, each expert: Linear(dim, hidden) → GELU → Linear(hidden, dim)
        - `forward(x)`: (B, T, dim) → `(out, aux)`
        - per token: take the top-k router logits, softmax **over these k**, weighted sum of those experts
        - each expert may only compute the tokens it was assigned
        - `aux`: load-balancing loss = experts · Σₑ fₑ · pₑ, where fₑ = share of all token-expert assignments that went to e, and pₑ = mean full-softmax probability of e. It equals 1 when perfectly balanced""",
        """
        class MoE(nn.Module):
            def __init__(self, dim, hidden, experts, k):
                super().__init__()
                ...

            def forward(self, x):
                ...
                return out, aux
        """,
        """
        def _ref(m, x, k):
            l = m.router(x); v, i = l.topk(k, -1); w = v.softmax(-1); all_ = torch.stack([e(x) for e in m.experts], -2); return (all_.gather(-2, i[..., None].expand(*i.shape, x.shape[-1])) * w[..., None]).sum(-2), i, l
        def test_output():
            "Weighted sum of the k chosen experts"
            m = sol.MoE(16, 32, 6, 2); x = torch.randn(3, 5, 16); close(m(x)[0], _ref(m, x, 2)[0])
        def test_sparse():
            "Every expert sees only its own tokens"
            m = sol.MoE(8, 16, 4, 2); n = [0]; [e.register_forward_hook(lambda _, a, o: n.__setitem__(0, n[0] + a[0].numel() // 8)) for e in m.experts]; m(torch.randn(4, 25, 8)); assert n[0] == 200, f"experts processed {n[0]} tokens instead of 200"
        def test_aux():
            "The balancing loss is right"
            m = sol.MoE(8, 16, 4, 2); x = torch.randn(6, 10, 8); _, i, l = _ref(m, x, 2); f = torch.bincount(i.flatten(), minlength=4) / i.numel(); p = l.softmax(-1).flatten(0, 1).mean(0); close(m(x)[1], 4 * (f * p).sum())
        def test_collapse():
            "aux reports a collapsed router, and its gradient repairs it"
            m = sol.MoE(8, 16, 4, 1)
            with torch.no_grad(): m.router.weight.zero_(); m.router.weight[0] = .3
            x = torch.randn(4, 50, 8).abs(); a0 = m(x)[1]; assert a0 > 1.2, f"aux = {a0.item():.2f}"; o = torch.optim.Adam(m.router.parameters(), .02)
            for _ in range(150): o.zero_grad(); m(x)[1].backward(); o.step()
            assert m(x)[1] < 1.1, f"aux after training on it: {m(x)[1].item():.2f}"
        def test_unused():
            "An expert without tokens does not crash"
            m = sol.MoE(8, 16, 8, 1); assert m(torch.randn(1, 1, 8))[0].isfinite().all()
        """,
        """
        class MoE(nn.Module):
            def __init__(self, dim, hidden, experts, k):
                super().__init__()
                self.k = k
                self.router = nn.Linear(dim, experts, bias=False)
                self.experts = nn.ModuleList(
                    nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)) for _ in range(experts))

            def forward(self, x):
                E, flat = len(self.experts), x.flatten(0, 1)
                logits = self.router(flat)
                top, idx = logits.topk(self.k, -1)
                w = top.softmax(-1)
                out = torch.zeros_like(flat)
                for e, expert in enumerate(self.experts):
                    tok, slot = (idx == e).nonzero(as_tuple=True)
                    if len(tok):
                        out = out.index_add(0, tok, expert(flat[tok]) * w[tok, slot, None])
                share = torch.bincount(idx.flatten(), minlength=E) / idx.numel()
                aux = E * (share * logits.softmax(-1).mean(0)).sum()
                return out.view_as(x), aux
        """, ["Flatten batch and time: then you have a list of tokens. Loop over *experts*, not over tokens.", "`(idx == e).nonzero(as_tuple=True)` tells you which tokens chose expert e, and in which of the k slots.", "`index_add` writes results back to the right tokens."]),
    choice("Without a balancing term, routers often collapse to a few experts. Why?", ["Random initialisation is broken", "Experts chosen early get more training, become better, and are chosen even more", "Softmax has a bug with many classes", "The GPU prefers the first expert"], 1, "Rich get richer. The aux loss is one answer; another is a small bias per expert that is adjusted without any gradient (as in DeepSeek-V3)."),
]),
quest("gqa", "Sharing keys", 12, [
    card("Trim the cache", """
        In the KV-cache quest you saw: keys and values eat the memory. **Grouped-query attention** lets several query heads share one K/V head.

        32 query heads with 8 KV heads: the cache shrinks to a quarter, with quality almost unchanged. One KV head for all is called multi-query."""),
    code("Grouped-query attention", """
        Write `gqa(q, k, v)`, causal:

        - q: (B, H, T, D), k and v: (B, G, T, D), H divisible by G
        - neighbouring query heads share: heads 0…H/G−1 use KV head 0, and so on
        - return (B, H, T, D)""",
        """
        def gqa(q, k, v):
            ...
        """,
        """
        def test_value():
            "Neighbouring heads share a KV head"
            q, k, v = torch.randn(2, 6, 5, 8), torch.randn(2, 2, 5, 8), torch.randn(2, 2, 5, 8); i = torch.tensor([0, 0, 0, 1, 1, 1]); close(sol.gqa(q, k, v), F.scaled_dot_product_attention(q, k[:, i], v[:, i], is_causal=True))
        def test_extremes():
            "G = H is normal attention, G = 1 is multi-query"
            q = torch.randn(1, 4, 5, 8)
            for G in (4, 1): k, v = torch.randn(1, G, 5, 8), torch.randn(1, G, 5, 8); close(sol.gqa(q, k, v), F.scaled_dot_product_attention(q, k.expand(1, 4, 5, 8), v.expand(1, 4, 5, 8), is_causal=True))
        """,
        """
        def gqa(q, k, v):
            r = q.shape[1] // k.shape[1]
            return F.scaled_dot_product_attention(q, k.repeat_interleave(r, 1), v.repeat_interleave(r, 1), is_causal=True)
        """, ["Bring K and V to H heads, then it is normal attention.", "`repeat` gives 0 1 0 1, `repeat_interleave` gives 0 0 1 1. Which one do you need?"]),
]),
quest("stride", "Fetch less often", 18, [
    card("When the cache leaves the GPU", """
        At 100k tokens and a big batch, the KV cache no longer fits. **Retrieval** methods like ShadowKV keep it in CPU memory and fetch only the few entries each query needs.

        But then fetching eats about three quarters of the time. **StrideKV** (arXiv 2612.35527) fetches only every *s*-th step and reuses the set in between. All requests in the batch share the same clock, so nobody waits."""),
    number("Fetching takes 75 % of decode time. With stride s = 2 you fetch half as often. What is the ideal speedup?", 1.6, "1 / (0.25 + 0.75 / 2) = 1.6. The paper measured 1.34 to 1.66 over ShadowKV.", .01),
    lab("How stale is stale?", "Queries drift slowly, as in real generation. We fetch the 32 best of 4,000 keys every s-th step and compare with fetching every step.",
        "With s = 2, how much of the ideal set do we still have on average?", ["About 10 %", "About 40 %", "About 90 %", "Exactly 100 %"], 2,
        "Neighbouring steps want nearly the same entries. The error grows with s, so small strides are the sweet spot. In the paper s = 2 cost 0.6 points on average against ShadowKV, and full attention stayed the most accurate on every model.",
        """
        torch.manual_seed(0)
        keys = F.normalize(torch.randn(4000, 64), dim=-1)
        q = torch.randn(200, 64)
        for t in range(1, 200): q[t] = 0.995 * q[t - 1] + (1 - 0.995**2) ** 0.5 * q[t]      # slow drift
        best = [set(r.tolist()) for r in (q @ keys.T).topk(32).indices]
        for s in [1, 2, 4, 8, 16, 32]:
            kept = sum(len(best[t] & best[t - t % s]) for t in range(200)) / (200 * 32)
            track(math.log2(s), overlap=kept)
            print(f"s = {s:2d}   still right: {kept:.0%}   fetches: {math.ceil(200 / s)}")
        """),
    code("Build StrideKV", """
        Write `stride_decode(q, K, V, k, v, budget, s)` → `(out, moved)`.

        - `q, k, v`: (B, T, D), one per decode step. `K, V`: (B, N, D), the old cache in CPU memory
        - at step t with t mod s = 0: every request picks its `budget` best old entries by q·K. Otherwise the last pick stays
        - attention at step t sees the picked entries **plus** all new entries 0 … t. Scale by √D
        - `out`: (B, T, D). `moved`: int, how many entries travelled to the GPU over the whole batch. Entries that are already there are not moved again""",
        """
        def stride_decode(q, K, V, k, v, budget, s):
            ...
            return out, moved
        """,
        """
        def _d(B=3, T=7, N=40, D=8): return [torch.randn(B, n, D) for n in (T, N, N, T, T)]
        def _ref(q, K, V, k, v, n, s):
            B, T, D = q.shape; O = torch.zeros(B, T, D); M = 0
            for b in range(B):
                W = set()
                for t in range(T):
                    if t % s == 0: N = set((K[b] @ q[b, t]).topk(n).indices.tolist()); M += len(N - W); W = N
                    i = sorted(W); a, c = torch.cat([K[b, i], k[b, :t + 1]]), torch.cat([V[b, i], v[b, :t + 1]]); O[b, t] = (a @ q[b, t] / D ** .5).softmax(0) @ c
            return O, M
        def test_full():
            "A budget that covers everything equals full attention"
            q, K, V, k, v = _d(); o, m = sol.stride_decode(q, K, V, k, v, 40, 3); r, _ = _ref(q, K, V, k, v, 40, 1); close(o, r, tol=1e-4); assert m == 120, f"moved {m}, expected 120: each entry once"
        def test_stride():
            "Fetch on the schedule, reuse in between"
            for s in (1, 2, 3): d = _d(); close(sol.stride_decode(*d, 5, s)[0], _ref(*d, 5, s)[0], f"s={s}", tol=1e-4)
        def test_moved():
            "Only missing entries travel"
            for s in (1, 2, 4): d = _d(); a, b = sol.stride_decode(*d, 6, s)[1], _ref(*d, 6, s)[1]; assert int(a) == b, f"s={s}: moved {int(a)}, needed {b}"
        def test_new():
            "The newest token always sees itself, even on reuse steps"
            q, K, V, k, v = _d(1, 4); v2 = v.clone(); v2[:, 3] += 5; a, b = sol.stride_decode(q, K, V, k, v, 5, 4)[0], sol.stride_decode(q, K, V, k, v2, 5, 4)[0]; close(a[:, :3], b[:, :3]); assert (a[:, 3] - b[:, 3]).abs().max() > 1e-3
        """,
        """
        def stride_decode(q, K, V, k, v, budget, s):
            B, T, D = q.shape
            rows = torch.arange(B, device=q.device)[:, None]
            on_gpu = torch.zeros(K.shape[:2], dtype=torch.bool, device=q.device)
            out, moved = [], 0
            for t in range(T):
                if t % s == 0:
                    pick = (K @ q[:, t, :, None])[..., 0].topk(budget, dim=-1).indices
                    want = torch.zeros_like(on_gpu)
                    want[rows, pick] = True
                    moved += (want & ~on_gpu).sum().item()
                    on_gpu = want
                    Kw, Vw = K[rows, pick], V[rows, pick]
                keys = torch.cat([Kw, k[:, :t + 1]], 1)
                vals = torch.cat([Vw, v[:, :t + 1]], 1)
                w = (keys @ q[:, t, :, None] / D ** 0.5).softmax(1)
                out.append((w * vals).sum(1))
            return torch.stack(out, 1), moved
        """, ["A loop over the steps is right here: decoding is sequential. The batch should stay vectorised.", "`K[rows, pick]` with rows (B, 1) and pick (B, budget) picks per request.", "For `moved`, keep a bool table (B, N) of what is on the GPU. New = wanted and not there."]),
    choice("Your service answers short chats of 2,000 tokens, and the cache fits on the GPU. Does StrideKV help?", ["Yes, always 1.6 times faster", "No: there is nothing to fetch, so nothing to skip", "Yes, but only with s = 3", "It would improve accuracy"], 1,
        "It speeds up *retrieval from CPU memory* at long context and large batch. Without that bottleneck you only lose accuracy. Always ask which bottleneck a method removes."),
]),
quest("spec", "Speculative decoding", 20, [
    card("Guess fast, check once", """
        A small **draft model** quickly proposes several tokens. The large model checks them all in *one* pass, which costs about as much as one token.

        Accept the good ones, correct the first bad one. Done right, the output follows **exactly** the large model's distribution. Free speed, no loss in quality."""),
    code("Accept or correct", """
        The heart of it. Write `spec_step(p, q, x, u)` for **one** position and N parallel samples:

        - `p`: (N, V) target distribution, `q`: (N, V) draft distribution, `x`: (N,) tokens drawn from q, `u`: (N,) uniform random numbers
        - accept x if u < p(x) / q(x)
        - otherwise draw a new token from the residual: max(p − q, 0), normalised
        - return `(tokens, accepted)`; use `torch.multinomial` for the redraw""",
        """
        def spec_step(p, q, x, u):
            ...
            return tokens, accepted
        """,
        """
        def _s(N=400000, V=6):
            p, q = (torch.randn(V) * 1.2).softmax(0), (torch.randn(V) * 1.2).softmax(0); x = torch.multinomial(q, N, replacement=True); return p, q, x, torch.rand(N)
        def test_exact():
            "The result follows exactly the target distribution"
            p, q, x, u = _s(); N = len(x); t, a = sol.spec_step(p.expand(N, -1), q.expand(N, -1), x, u); close(torch.bincount(t, minlength=6) / N, p, "frequencies", tol=.006)
        def test_rate():
            "Acceptance rate = Σ min(p, q)"
            p, q, x, u = _s(); N = len(x); _, a = sol.spec_step(p.expand(N, -1), q.expand(N, -1), x, u); close(a.float().mean(), torch.minimum(p, q).sum(), tol=.006)
        def test_keep():
            "Accepted tokens stay unchanged"
            p, q, x, u = _s(1000); t, a = sol.spec_step(p.expand(1000, -1), q.expand(1000, -1), x, u); assert (t[a] == x[a]).all() and (t[~a] != x[~a]).all()
        def test_same():
            "Draft = target: everything is accepted, nothing crashes"
            p, _, _, u = _s(500); x = torch.multinomial(p, 500, replacement=True); P = p.expand(500, -1); t, a = sol.spec_step(P, P, x, u); assert a.all() and (t == x).all()
        """,
        """
        def spec_step(p, q, x, u):
            i = x[:, None]
            accepted = u < (p.gather(1, i) / q.gather(1, i)).squeeze(1)
            tokens = x.clone()
            if (~accepted).any():
                residual = (p - q)[~accepted].clamp(min=0)      # multinomial normalises for us
                tokens[~accepted] = torch.multinomial(residual, 1).squeeze(1)
            return tokens, accepted
        """, ["Compute accept/reject for all, then redraw only the rejected ones.", "What happens in `multinomial` if a row consists only of zeros? When does that occur?"]),
    number("The draft model proposes 4 tokens, each accepted with probability 0.8. How many tokens do you get per pass of the large model on average (including the corrected or extra one)?", 3.362, "1 + 0.8 + 0.8² + 0.8³ + 0.8⁴ = 3.36.", tol=0.01),
]),
quest("parallel", "Many GPUs, one model", 14, [
    card("Three ways to split", """
        **Data parallel**: every GPU has the whole model, each sees other data, gradients are averaged.
        **Tensor parallel**: one matrix is cut into pieces.
        **Pipeline parallel**: every GPU holds some of the layers.

        Large runs combine all three. The art is to keep communication from becoming the bottleneck."""),
    code("Tensor parallelism on paper GPUs", """
        Simulate two linear layers split across n "devices" (list entries). No device may ever hold a full matrix.

        - `split(W1, W2, n)` → list of n pairs `(a, b)`. W1: (H, D), W2: (D, H). Split so that every device computes its own slice of the hidden units
        - `device_forward(shard, x)` → what **one** device computes on its own: x (B, D), ReLU in between
        - `all_reduce(parts)` → combines the results into `relu(x W1ᵀ) W2ᵀ`

        Only **one** round of communication is allowed: the one in `all_reduce`.""",
        """
        def split(W1, W2, n):
            ...

        def device_forward(shard, x):
            ...

        def all_reduce(parts):
            ...
        """,
        """
        def test_equal():
            "The same result as one GPU"
            W1, W2, x = torch.randn(12, 8), torch.randn(8, 12), torch.randn(5, 8); want = F.relu(x @ W1.T) @ W2.T
            for n in (1, 2, 4): close(sol.all_reduce([sol.device_forward(s, x) for s in sol.split(W1, W2, n)]), want, f"{n} devices", tol=1e-3)
        def test_memory():
            "Every device holds only 1/n of the weights"
            sh = sol.split(torch.randn(12, 8), torch.randn(8, 12), 4); assert len(sh) == 4 and all(a.numel() + b.numel() == 48 for a, b in sh), [a.numel() + b.numel() for a, b in sh]
        """,
        """
        def split(W1, W2, n):
            return list(zip(W1.chunk(n, 0), W2.chunk(n, 1)))    # rows of W1, columns of W2 = hidden units

        def device_forward(shard, x):
            a, b = shard
            return F.relu(x @ a.T) @ b.T

        def all_reduce(parts):
            return torch.stack(parts).sum(0)
        """, ["The output is a sum over the hidden units. So each device can deliver a partial sum.", "Which dimension of W1 are the hidden units? And which of W2?"]),
    choice("Between which GPUs do you put tensor parallelism?", ["Between data centres", "Inside one server with the fastest links (such as NVLink)", "It does not matter", "Between server and laptop"], 1, "Tensor parallelism communicates in every layer. Data parallelism talks only once per step and tolerates slower networks."),
]),
quest("boss", "Boss: Shrink it", 40, [
    code("Three bits per weight", """
        You get a trained GPT. Squeeze it, without it becoming stupid.

        Write `compress(model, batches)` and return the model.
        - `batches()` returns fresh training data `(x, y)`. You may train
        - rule: in every 2-D weight, count the distinct values of each row. A row with at most 2ᵇ different values costs b bits per weight (the matrix is billed by its most expensive row)
        - target: **≤ 3.0 bits** on average over all 2-D weights, and validation loss at most **4 % worse**
        - 60 seconds

        Naive rounding will not be enough.""",
        """
        def bits_used(model):
            total = cost = 0
            for p in model.parameters():
                if p.dim() == 2:
                    most = max(len(row.unique()) for row in p.detach())
                    cost += math.ceil(math.log2(max(most, 2))) * p.numel()
                    total += p.numel()
            return cost / total


        @torch.no_grad()
        def compress(model, batches):
            for p in model.parameters():
                if p.dim() == 2:
                    scale = p.abs().max() / 3
                    p.copy_((p / scale).round() * scale)
            return model
        """,
        """
        def _bits(model):
            total = cost = 0
            for p in model.parameters():
                if p.dim() == 2: most = max(len(r.unique()) for r in p.detach().cpu()); cost += math.ceil(math.log2(max(most, 2))) * p.numel(); total += p.numel()
            return cost / total
        def test_boss():
            "≤ 3.0 bits, and at most 4 % more loss"
            import time; tr, va, V, _ = char_data(); m = TinyGPT(V, block=64, dim=128, layers=2).to(DEVICE); o = torch.optim.AdamW(m.parameters(), 2e-3); N = 1200 if DEVICE == "cuda" else 300
            for i in range(N):
                for g in o.param_groups: g["lr"] = 2e-3 * (1 - i / N) + 1e-5
                x, y = get_batch(tr, 64, 64); l = F.cross_entropy(m(x).flatten(0, 1), y.flatten()); o.zero_grad(); l.backward(); o.step()
            a = val_loss(m, va, 64, 40); n0 = sum(p.numel() for p in m.parameters()); t = time.time(); m = sol.compress(m, lambda: get_batch(tr, 64, 64)); s = time.time() - t
            assert sum(p.numel() for p in m.parameters()) == n0, "the architecture must stay the same"; b, bits = val_loss(m, va, 64, 40), _bits(m); RESULT.update(rise=b / a - 1, bits=bits)
            msg = f"{bits:.2f} bits, loss {a:.3f} -> {b:.3f} ({b/a-1:+.1%}), {s:.0f}s"; assert bits <= 3.0 and b <= a * 1.04 and s < 66, msg; return msg
        def test_stretch_two():
            "Bonus: ≤ 3.0 bits, with at most 2 % more loss"
            assert RESULT.get("bits", 9) <= 3.0 and RESULT.get("rise", 9) <= .02, f"{RESULT.get('bits', 9):.2f} bits, {RESULT.get('rise', 9):+.1%}"
        """,
        """
        import time

        def project(W, bits):
            # best symmetric grid per row: try several clipping points, keep the one with the lowest error
            half = 2 ** bits // 2
            levels = (torch.arange(half, device=W.device) + 0.5)
            levels = torch.cat([-levels.flip(0), levels])          # 2^bits evenly spaced values
            top, best, err = W.abs().amax(1, keepdim=True).clamp(min=1e-8), None, None
            for clip in torch.linspace(0.3, 1.0, 15):
                s = top * clip / half
                Q = ((W / s - 0.5).round() + 0.5).clamp(levels[0], levels[-1]) * s
                e = ((Q - W) ** 2).sum(1, keepdim=True)
                if best is None: best, err = Q, e
                else: best, err = torch.where(e < err, Q, best), torch.minimum(e, err)
            return best


        def compress(model, batches, bits=3, seconds=50):
            t0 = time.time()
            weights = [p for p in model.parameters() if p.dim() == 2]
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
            while (t := (time.time() - t0) / seconds) < 1:
                for g in opt.param_groups: g["lr"] = 1e-3 * (1 - t) + 1e-6
                full = [p.detach().clone() for p in weights]       # quantization-aware training:
                with torch.no_grad():                              # compute the gradient at the quantized weights,
                    for p in weights: p.copy_(project(p, bits))    # apply it to the full-precision copy
                x, y = batches()
                loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward()
                with torch.no_grad():
                    for p, f in zip(weights, full): p.copy_(f)
                opt.step()
            with torch.no_grad():
                for p in weights: p.copy_(project(p, bits))
            return model
        """,
        ["First one scale per row. Then ask whether the largest weight really has to fit on the ruler (clipping).", "You have training data and 60 seconds. What if the model learns to live with coarse weights?", "Straight-through: gradient at the rounded weights, update on the exact ones."], timeout=150),
], boss=True),
])
