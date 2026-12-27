from ..dsl import *

world("workshop", "PyTorch workshop", "From writing PyTorch to thinking in it: index, inspect, feed, speed up.", "PyTorch in practice", [
quest("index", "Grab the right numbers", 18, [
    card("Three ways to pick", """
        Models put out huge tables. You usually need a few entries. Three tools cover almost everything:

        - **mask**: True/False of the same shape
        - **gather**: one position per row, given as numbers
        - **index_add_**: the way back, sum values into groups""",
        """
        x = torch.tensor([[10, 11, 12],
                          [20, 21, 22]])
        x[x > 11]                                      # [12, 20, 21, 22]
        x.gather(1, torch.tensor([[2], [0]]))          # [[12], [20]]    (2, 1)
        x[torch.arange(2), torch.tensor([2, 0])]       # [12, 20]        (2,)

        group, value = torch.tensor([0, 1, 0]), torch.tensor([1., 5., 2.])
        torch.zeros(2).index_add_(0, group, value)     # [3, 5]
        """),
    choice("`logp` is (B, T, V), `y` is (B, T) with token ids. You want the log-probability of each right token. What fits?",
        ["`logp[y]`", "`logp.gather(-1, y[..., None])[..., 0]`", "`logp[:, :, y]`", "`logp.max(-1)`"], 1,
        "`gather` needs the same number of dims, so `y` gets an extra one at the end, which you drop afterwards. This line sits in every RL and DPO codebase. `logp[:, :, y]` runs too, and silently builds a giant (B, T, B, T) table."),
    code("Five picks, no loops", """
        - `picked(logp, y)`: (B, T, V), (B, T) → (B, T)
        - `length_mask(lengths, T)`: (B,) → (B, T), True where the position is < length
        - `last_hidden(h, lengths)`: (B, T, D) → (B, D), the last **real** position of each row
        - `keep_top(logits, k)`: all but the k largest per row become −inf
        - `group_mean(values, group, n)`: (N,), ids 0…n−1 → (n,). Empty groups give 0""",
        """
        def picked(logp, y):
            ...

        def length_mask(lengths, T):
            ...

        def last_hidden(h, lengths):
            ...

        def keep_top(logits, k):
            ...

        def group_mean(values, group, n):
            ...
        """,
        """
        def test_picked():
            "picked"
            l, y = torch.randn(3, 5, 7), torch.randint(7, (3, 5)); close(sol.picked(l, y), torch.tensor([[l[b, t, y[b, t]] for t in range(5)] for b in range(3)]))
        def test_mask():
            "length_mask"
            assert sol.length_mask(torch.tensor([1, 3]), 3).tolist() == [[True, False, False], [True, True, True]]
        def test_last():
            "last_hidden"
            h = torch.randn(3, 6, 4); close(sol.last_hidden(h, torch.tensor([1, 6, 3])), torch.stack([h[0, 0], h[1, 5], h[2, 2]]))
        def test_top():
            "keep_top leaves the input alone"
            x = torch.tensor([[1., 5., 3., 4.], [9., 0., 2., 1.]]); c = x.clone(); r = sol.keep_top(x, 2); i = float("-inf"); assert r.tolist() == [[i, 5, i, 4], [9, i, 2, i]], r; close(x, c, "your function changed its input")
        def test_group():
            "group_mean, also for empty groups"
            close(sol.group_mean(torch.tensor([1., 2., 3., 10.]), torch.tensor([0, 2, 0, 2]), 4), [2., 0., 6., 0.])
        """,
        """
        def picked(logp, y):
            return logp.gather(-1, y[..., None])[..., 0]

        def length_mask(lengths, T):
            return torch.arange(T, device=lengths.device) < lengths[:, None]

        def last_hidden(h, lengths):
            return h[torch.arange(len(h), device=h.device), lengths - 1]

        def keep_top(logits, k):
            kth = logits.topk(k, -1).values[..., -1:]
            return logits.masked_fill(logits < kth, float("-inf"))

        def group_mean(values, group, n):
            total = torch.zeros(n, dtype=values.dtype).index_add_(0, group, values)
            count = torch.bincount(group, minlength=n)
            return total / count.clamp(min=1)
        """, ["`torch.arange(T) < lengths[:, None]`: broadcasting compares every position with every length.", "For `last_hidden`, use two index lists together: row numbers and positions.", "`topk(k).values[..., -1:]` is the smallest value that may stay."]),
]),
quest("einsum", "Name your axes", 14, [
    card("One notation for every product", """
        `einsum` lets you **name** the axes instead of juggling transposes. Two rules:

        - a letter in both inputs: line them up and multiply
        - a letter missing after the arrow: sum over it""",
        """
        torch.einsum("ij,jk->ik", A, B)        # matrix product
        torch.einsum("bd,bd->b", x, y)         # one dot product per row
        torch.einsum("bij->bji", x)            # transpose
        torch.einsum("ij->", A)                # sum of everything
        """),
    choice("`torch.einsum('bqd,bkd->bqk', q, k)` computes…", ["one number per batch", "how well every query matches every key, per batch", "a weighted average of the keys", "an error: d appears twice"], 1,
        "d is gone after the arrow, so it is summed: a dot product. q and k both stay, so you get every pair. You just read attention scores without a single transpose."),
    code("Four contractions", """
        One `einsum` each.

        - `scores(q, k)`: (B, H, T, D), (B, H, S, D) → (B, H, T, S)
        - `mix(weights, v)`: (B, H, T, S), (B, H, S, D) → (B, H, T, D)
        - `bilinear(x, W, y)`: (N, D), (D, E), (N, E) → (N,), the number xᵀWy per row
        - `covariance(x)`: (N, D), already centred → (D, D), divided by N""",
        """
        def scores(q, k):
            return torch.einsum("", q, k)

        def mix(weights, v):
            return torch.einsum("", weights, v)

        def bilinear(x, W, y):
            return torch.einsum("", x, W, y)

        def covariance(x):
            return torch.einsum("", x, x) / len(x)
        """,
        """
        def test_scores():
            "scores"
            q, k = torch.randn(2, 3, 4, 5), torch.randn(2, 3, 6, 5); close(sol.scores(q, k), q @ k.transpose(-2, -1))
        def test_mix():
            "mix"
            w, v = torch.randn(2, 3, 4, 6), torch.randn(2, 3, 6, 5); close(sol.mix(w, v), w @ v)
        def test_bilinear():
            "bilinear"
            x, W, y = torch.randn(4, 3), torch.randn(3, 2), torch.randn(4, 2); close(sol.bilinear(x, W, y), ((x @ W) * y).sum(1))
        def test_cov():
            "covariance"
            x = torch.randn(9, 3); close(sol.covariance(x), x.T @ x / 9)
        """,
        """
        def scores(q, k):
            return torch.einsum("bhtd,bhsd->bhts", q, k)

        def mix(weights, v):
            return torch.einsum("bhts,bhsd->bhtd", weights, v)

        def bilinear(x, W, y):
            return torch.einsum("nd,de,ne->n", x, W, y)

        def covariance(x):
            return torch.einsum("ni,nj->ij", x, x) / len(x)
        """, ["Write the shapes from the task as letters first. Then ask which letters survive.", "Covariance uses the same tensor twice, with two different letters for its second axis."], xp=40),
]),
quest("module", "What a module knows", 18, [
    card("Parameter, buffer, or nothing", """
        A module treats its tensors in three ways:

        - `nn.Parameter`: trained, saved, moved to the GPU
        - `register_buffer`: **not** trained, but saved and moved (running averages, masks)
        - plain `self.x = tensor`: ignored. It stays on the CPU and is missing from your checkpoint""",
        """
        self.w = nn.Parameter(torch.randn(8))          # in .parameters() and .state_dict()
        self.register_buffer("mean", torch.zeros(8))   # only in .state_dict()
        self.oops = torch.zeros(8)                     # in neither
        """),
    choice("You collect layers in a normal Python list: `self.layers = [nn.Linear(8, 8) for _ in range(4)]`. Training runs without an error. What is wrong?",
        ["Nothing", "The optimiser never sees these layers, so they are never trained", "The layers share their weights", "It is only slower"], 1,
        "Modules only register what they recognise. A plain list hides its content. Use `nn.ModuleList`. A quick check that catches this: print the parameter count."),
    code("A layer with a memory", """
        `class RunningNorm(nn.Module)`, `__init__(dim, momentum=0.1)`, input (N, dim):

        - buffers `mean` (starts at 0) and `var` (starts at 1), both (dim,)
        - in training: first update `buffer ← (1 − momentum)·buffer + momentum·batch value`, without gradient (variance with `unbiased=False`)
        - in both modes return (x − mean) / √(var + 1e-5), using the **buffers**
        - a learnable `scale` (dim,), starting at 1, multiplies the result""",
        """
        class RunningNorm(nn.Module):
            def __init__(self, dim, momentum=0.1):
                super().__init__()
                ...

            def forward(self, x):
                if self.training:
                    ...
                return ...
        """,
        """
        def test_registered():
            "Trained: scale. Saved: scale, mean, var"
            m = sol.RunningNorm(3); assert {n for n, _ in m.named_parameters()} == {"scale"}, [n for n, _ in m.named_parameters()]; assert {"scale", "mean", "var"} <= set(m.state_dict()), list(m.state_dict())
        def test_train():
            "Training updates the memory"
            m = sol.RunningNorm(2, .5); x = torch.tensor([[1., 0.], [3., 4.]]); y = m(x); close(m.mean, [1., 1.]); close(m.var, [1., 2.5]); close(y, (x - m.mean) / (m.var + 1e-5).sqrt())
        def test_eval():
            "eval() freezes the memory"
            m = sol.RunningNorm(2).eval(); m(torch.randn(8, 2) + 5); close(m.mean, [0., 0.])
        def test_graph():
            "The memory does not drag the tape along"
            m = sol.RunningNorm(2); [m(torch.randn(4, 2, requires_grad=True)).sum().backward() for _ in range(3)]; assert not m.mean.requires_grad and m.scale.grad is not None
        def test_reload():
            "Survives saving and loading"
            a, b = sol.RunningNorm(2), sol.RunningNorm(2); [a(torch.randn(16, 2) * 3 + 1) for _ in range(5)]; b.load_state_dict(a.state_dict()); x = torch.randn(4, 2); close(b.eval()(x), a.eval()(x))
        """,
        """
        class RunningNorm(nn.Module):
            def __init__(self, dim, momentum=0.1):
                super().__init__()
                self.momentum = momentum
                self.scale = nn.Parameter(torch.ones(dim))
                self.register_buffer("mean", torch.zeros(dim))
                self.register_buffer("var", torch.ones(dim))

            def forward(self, x):
                if self.training:
                    with torch.no_grad():
                        self.mean.lerp_(x.mean(0), self.momentum)
                        self.var.lerp_(x.var(0, unbiased=False), self.momentum)
                return self.scale * (x - self.mean) / (self.var + 1e-5).sqrt()
        """, ["`self.training` is switched by `model.train()` and `model.eval()`.", "Update inside `torch.no_grad()`, in place: `self.mean.mul_(1 - m).add_(m * x.mean(0))`."]),
    code("Not everyone gets decay", """
        Real training scripts use weight decay on matrices, but not on biases and norm layers.

        Write `param_groups(model, weight_decay)` → a list of two dicts for the optimiser: first all trainable parameters with **2 or more dims** (with decay), then the rest (decay 0). Skip frozen parameters, and count shared ones once.""",
        """
        def param_groups(model, weight_decay):
            ...
        """,
        """
        def _m():
            m = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 4), nn.LayerNorm(4), nn.Linear(4, 10)); m[3].weight = m[0].weight; m[1].bias.requires_grad_(False); return m
        def test_split():
            "Matrices with decay, the rest without"
            g = sol.param_groups(_m(), .1); assert [x["weight_decay"] for x in g] == [.1, 0]; assert sorted(tuple(p.shape) for p in g[0]["params"]) == [(4, 4), (10, 4)] and sorted(tuple(p.shape) for p in g[1]["params"]) == [(4,), (4,), (10,)], [[tuple(p.shape) for p in x["params"]] for x in g]
        def test_optim():
            "The optimiser accepts it"
            torch.optim.AdamW(sol.param_groups(_m(), .1), lr=1e-3)
        """,
        """
        def param_groups(model, weight_decay):
            params = [p for p in model.parameters() if p.requires_grad]
            return [
                {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
                {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
            ]
        """, ["`model.parameters()` already lists shared parameters only once.", "`p.dim()` is 2 for a matrix and 1 for a bias."], xp=40),
]),
quest("hooks", "X-ray vision", 16, [
    card("Look inside without touching the code", """
        A **hook** is a function that PyTorch calls whenever a layer has run. You see its input and output, even in a model you did not write.

        Interpretability research and serious debugging both start here. Always remove your hooks afterwards.""",
        """
        def spy(module, inputs, output):
            print(type(module).__name__, tuple(output.shape))

        handle = model[0].register_forward_hook(spy)
        model(x)
        handle.remove()
        """),
    code("Find the sick layer", """
        - `watch(model, x)`: run the model once, return a dict: name → standard deviation of the output (Python number), for every **leaf** module (one without children), in the order they run
        - `first_bad(model, x)`: name of the first leaf whose output contains NaN or infinity, else `None`

        No hook may stay behind, not even when the model crashes.""",
        """
        def watch(model, x):
            stats, handles = {}, []
            for name, module in model.named_modules():
                ...
            return stats

        def first_bad(model, x):
            ...
        """,
        """
        class Log(nn.Module):
            def forward(self, x): return x.log()
        class Boom(nn.Module):
            def forward(self, x): raise RuntimeError("boom")
        def _clean(m): return all(not k._forward_hooks for k in m.modules())
        def test_watch():
            "Every leaf, in order, with the right numbers"
            m = nn.Sequential(nn.Linear(4, 8), nn.Sequential(nn.ReLU(), nn.Linear(8, 2))); x = torch.randn(64, 4); r = sol.watch(m, x); assert list(r) == ["0", "1.0", "1.1"], list(r); assert abs(r["0"] - m[0](x).std().item()) < 1e-5 and isinstance(r["0"], float); assert _clean(m), "a hook stayed behind"
        def test_bad():
            "Finds where the NaN is born"
            m = nn.Sequential(nn.Linear(4, 4), Log(), nn.Linear(4, 4)); x = torch.randn(32, 4); assert sol.first_bad(m, x) == "1", sol.first_bad(m, x); assert sol.first_bad(nn.Sequential(nn.Linear(4, 4)), x) is None; assert _clean(m)
        def test_crash():
            "Cleans up after a crash"
            m = nn.Sequential(nn.Linear(4, 4), Boom())
            try: sol.watch(m, torch.randn(2, 4))
            except RuntimeError: pass
            assert _clean(m), "the model crashed and your hooks are still attached"
        """,
        """
        def leaves(model, x, look):
            handles = []
            for name, module in model.named_modules():
                if not list(module.children()):
                    handles.append(module.register_forward_hook(lambda m, i, out, name=name: look(name, out)))
            try:
                with torch.no_grad():
                    model(x)
            finally:
                for h in handles:
                    h.remove()

        def watch(model, x):
            stats = {}
            leaves(model, x, lambda name, out: stats.update({name: out.std().item()}))
            return stats

        def first_bad(model, x):
            bad = []
            leaves(model, x, lambda name, out: None if out.isfinite().all() else bad.append(name))
            return bad[0] if bad else None
        """, ["A leaf: `not list(module.children())`.", "Functions made in a loop all see the *last* name. Fix it as a default argument: `lambda m, i, o, name=name: …`.", "`try: … finally: …` runs the clean-up in every case."]),
    choice("The loss turns into NaN at step 4,000. Your `first_bad` says: layer 7, a softmax. Its **input** was already full of numbers around 10⁵. Where is the cause?",
        ["In the softmax", "Before it: activations have been growing, so look at the statistics over the last few hundred steps", "In the data loader", "In the optimiser's epsilon"], 1,
        "The place where it breaks is rarely the place where it starts. That is why you log activation and gradient sizes *all the time*, not only after the crash."),
]),
quest("loader", "Feed the beast", 18, [
    card("Dataset, sampler, collate", """
        A `DataLoader` is an assembly line:

        - the **dataset** answers: what is item 17?
        - the **sampler** answers: which items next?
        - **collate** glues single items into one batch

        Text has different lengths, so collate has to pad. Padding is wasted compute."""),
    number("Four texts with 10, 20, 30 and 100 tokens get padded into one batch. What **percentage** of the batch is padding?", 60, "The batch is 4 × 100 = 400 slots, and only 160 hold real tokens. 240 / 400 = 60 %.", .01, unit="%"),
    code("Glue a batch", """
        Write `collate(items, pad=0)`. `items` is a list of 1-D LongTensors, different lengths (at least 2). Return `(x, y)` for next-token training:

        - x: all tokens but the last, y: all but the first
        - padded on the right to the longest: x with `pad`, y with **−100** (`F.cross_entropy` ignores it)""",
        """
        def collate(items, pad=0):
            ...
            return x, y
        """,
        """
        def test_values():
            "Right shift, right padding"
            x, y = sol.collate([torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6])], pad=9); assert x.tolist() == [[1, 2, 3], [5, 9, 9]], x; assert y.tolist() == [[2, 3, 4], [6, -100, -100]], y
        def test_loader():
            "Works inside a real DataLoader"
            d = [torch.arange(n) for n in (3, 9, 5, 2, 7)]; b = list(torch.utils.data.DataLoader(d, batch_size=2, collate_fn=sol.collate)); assert [tuple(x.shape) for x, _ in b] == [(2, 8), (2, 4), (1, 6)]
        def test_loss():
            "Padding does not count in the loss"
            x, y = sol.collate([torch.tensor([1, 2, 3, 4]), torch.tensor([5, 6])]); l = torch.zeros(2, 3, 10); close(F.cross_entropy(l.flatten(0, 1), y.flatten()), torch.tensor(math.log(10)))
        """,
        """
        def collate(items, pad=0):
            T = max(len(t) for t in items) - 1
            x = torch.full((len(items), T), pad)
            y = torch.full((len(items), T), -100)
            for i, t in enumerate(items):
                x[i, : len(t) - 1] = t[:-1]
                y[i, : len(t) - 1] = t[1:]
            return x, y
        """, ["Make two tensors full of padding first. Then write the real tokens into them, row by row.", "`torch.nn.utils.rnn.pad_sequence(list, batch_first=True, padding_value=…)` does it in one line."], xp=40),
    code("Similar lengths together", """
        Write `class BucketSampler` for `DataLoader(batch_sampler=…)`: `__init__(lengths, batch, seed=0)`, `__iter__` yields lists of item numbers, `__len__` gives the number of batches.

        - every item exactly once per epoch
        - at most **15 %** padding on a wild mix of lengths
        - the order of the batches is random and **differs in every epoch**, but the same seed gives the same sequence of epochs""",
        """
        import random

        class BucketSampler:
            def __init__(self, lengths, batch, seed=0):
                ...

            def __iter__(self):
                ...

            def __len__(self):
                ...
        """,
        """
        import random as _r
        def _l(): r = _r.Random(3); return [int(r.expovariate(1 / 80)) + 2 for _ in range(1000)]
        def test_once():
            "Every item once, batches of the right size"
            s = sol.BucketSampler(_l(), 32); b = list(s); assert sorted(i for x in b for i in x) == list(range(1000)); assert len(b) == len(s) == 32 and max(map(len, b)) == 32
        def test_waste():
            "Little padding"
            l = _l(); b = list(sol.BucketSampler(l, 32)); slots = sum(max(l[i] for i in x) * len(x) for x in b); w = 1 - sum(l) / slots; assert w <= .15, f"{w:.0%} padding"; return f"{w:.1%} padding (random order: about 75 %)"
        def test_random():
            "Batches do not come sorted by length"
            l = _l(); m = [max(l[i] for i in x) for x in sol.BucketSampler(l, 32)]; assert m != sorted(m) and m != sorted(m, reverse=True)
        def test_epochs():
            "A new order every epoch, reproducible with the seed"
            a, b = sol.BucketSampler(_l(), 32, 5), sol.BucketSampler(_l(), 32, 5); e1, e2 = list(a), list(a); assert e1 != e2, "both epochs are identical"; assert e1 == list(b) and e2 == list(b)
        """,
        """
        import random

        class BucketSampler:
            def __init__(self, lengths, batch, seed=0):
                self.lengths, self.batch, self.rng = lengths, batch, random.Random(seed)

            def __iter__(self):
                noise = {i: n * self.rng.uniform(0.95, 1.05) for i, n in enumerate(self.lengths)}
                order = sorted(noise, key=noise.get)
                batches = [order[i : i + self.batch] for i in range(0, len(order), self.batch)]
                self.rng.shuffle(batches)
                yield from batches

            def __len__(self):
                return -(-len(self.lengths) // self.batch)
        """, ["Sort by length, cut into batches, then shuffle the batches.", "Create the random generator once in `__init__`. It moves on by itself with every epoch."]),
]),
quest("custom", "Bend the gradient", 16, [
    card("Write your own backward", """
        Autograd knows the slope of every built-in operation. Sometimes you want a **different** one: rounding has slope 0 everywhere, so nothing could ever learn through it.

        `forward` computes. `backward` receives the slope from above and returns the slope for each input.""",
        """
        class Double(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return 2 * x
            @staticmethod
            def backward(ctx, grad):     # chain rule: from above times own slope
                return 2 * grad

        y = Double.apply(x)
        """),
    code("Three honest liars", """
        Three functions, each with its own `torch.autograd.Function` behind it:

        - `ste_round(x)`: rounds, but passes the gradient through unchanged (**straight-through estimator**, the trick behind quantisation-aware training)
        - `reverse(x, strength)`: returns x unchanged, multiplies the gradient by −strength (makes a network *unlearn* a feature)
        - `safe_sqrt(x)`: √x with the true slope 1/(2√x), but slope **0** where x = 0 instead of infinity""",
        """
        class Round(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                ...

            @staticmethod
            def backward(ctx, grad):
                ...

        def ste_round(x):
            return Round.apply(x)

        def reverse(x, strength):
            ...

        def safe_sqrt(x):
            ...
        """,
        """
        def _g(f, v): x = torch.tensor(v, requires_grad=True); y = f(x); (y * torch.arange(1., len(v) + 1)).sum().backward(); return y, x.grad
        def test_round():
            "Rounds forward, passes the gradient through"
            y, g = _g(sol.ste_round, [.2, 1.7, -2.6]); close(y, [0., 2., -3.]); close(g, [1., 2., 3.])
        def test_reverse():
            "Identity forward, reversed backward"
            y, g = _g(lambda x: sol.reverse(x, .5), [4., 5.]); close(y, [4., 5.]); close(g, [-.5, -1.])
        def test_sqrt():
            "Right slope, and no infinity at 0"
            y, g = _g(sol.safe_sqrt, [0., 4., 9.]); close(y, [0., 2., 3.]); close(g, [0., 2 / 4, 3 / 6])
        def test_learn():
            "You can train through a rounding step"
            w = torch.tensor(0.2, requires_grad=True)
            for _ in range(200):
                l = (sol.ste_round(w * 3) - 6) ** 2; l.backward()
                with torch.no_grad(): w -= .01 * w.grad; w.grad = None
            assert l.item() == 0, f"loss is stuck at {l.item()}"
        """,
        """
        class Round(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                return x.round()

            @staticmethod
            def backward(ctx, grad):
                return grad

        class Reverse(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x, strength):
                ctx.strength = strength
                return x.view_as(x)

            @staticmethod
            def backward(ctx, grad):
                return -ctx.strength * grad, None

        class SafeSqrt(torch.autograd.Function):
            @staticmethod
            def forward(ctx, x):
                y = x.sqrt()
                ctx.save_for_backward(y)
                return y

            @staticmethod
            def backward(ctx, grad):
                (y,) = ctx.saved_tensors
                return torch.where(y > 0, grad / (2 * y.clamp(min=1e-30)), torch.zeros_like(y))

        def ste_round(x):
            return Round.apply(x)

        def reverse(x, strength):
            return Reverse.apply(x, strength)

        def safe_sqrt(x):
            return SafeSqrt.apply(x)
        """, ["`backward` returns one value per input of `forward`. For inputs that are not tensors, return None.", "`ctx.save_for_backward(y)` in forward, `(y,) = ctx.saved_tensors` in backward.", "`x.view_as(x)` returns x as a new node, so your backward really gets called."]),
    choice("How do you check that a hand-written `backward` is right?", ["Train and see if the loss falls", "Compare it with nudging the input: `torch.autograd.gradcheck` in float64", "Read it twice", "Compare the outputs of forward"], 1,
        "The nudge from Base camp, automated. Float64 matters, because float32 noise is larger than the nudge. A wrong gradient often still lets the loss fall, just worse, so watching the loss proves nothing."),
]),
quest("persample", "One gradient per example", 14, [
    lab("Who pulls the hardest?", "512 points in two groups. 10 of them carry the **wrong label**. We train briefly and then compute one gradient per example, instead of one for the whole batch.",
        "We sort all examples by the size of their gradient. How many of the top 10 are mislabelled?", ["0 or 1: random", "About half", "9 or 10"], 2,
        "The model has learned the pattern, so the examples that contradict it pull the hardest. This finds label errors, influential examples and poisoned data. It is also the core of private training, where every single gradient gets clipped.",
        """
        from torch.func import functional_call, grad, vmap
        y = torch.arange(512) % 2
        x = torch.randn(512, 2) * 0.6 + (y[:, None] * 4.0 - 2)
        wrong = torch.randperm(512)[:10]
        y[wrong] = 1 - y[wrong]

        model = nn.Sequential(nn.Linear(2, 16), nn.Tanh(), nn.Linear(16, 2))
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for step in range(150):
            loss = F.cross_entropy(model(x), y)
            opt.zero_grad(); loss.backward(); opt.step()

        def loss_of_one(params, xi, yi):                       # written for a single example
            return F.cross_entropy(functional_call(model, params, xi[None]), yi[None])

        params = dict(model.named_parameters())
        g = vmap(grad(loss_of_one), (None, 0, 0))(params, x, y)     # vmap turns it into a batch
        size = sum(v.flatten(1).pow(2).sum(1) for v in g.values()).sqrt().detach()
        top = size.topk(10).indices
        print("mislabelled in the top 10:", len(set(top.tolist()) & set(wrong.tolist())))
        print(f"typical size {size.median():.4f}, top 10 {size[top].mean():.2f}")
        """),
    card("Functions of functions", """
        `torch.func` treats your model as a pure function:

        - `grad(f)`: gives back a **function** that computes the slope of f
        - `vmap(f)`: turns a function for one example into one for a whole batch, without a loop

        Stack them: `vmap(grad(f))` means one gradient per example."""),
    code("Clip everyone", """
        The core of **DP-SGD**, private training. Write `private_grad(model, x, y, clip)` → dict: parameter name → gradient.

        - loss per example: cross-entropy. `x` (N, …), `y` (N,)
        - scale each example's **whole** gradient (all parameters together) down to length `clip` if it is longer. Shorter ones stay as they are
        - return the average over the examples (we leave out the noise)""",
        """
        from torch.func import functional_call, grad, vmap

        def private_grad(model, x, y, clip):
            params = {k: p.detach() for k, p in model.named_parameters()}
            ...
        """,
        """
        def _s(): return nn.Sequential(nn.Linear(3, 5), nn.Tanh(), nn.Linear(5, 4)), torch.randn(12, 3) * 3, torch.randint(4, (12,))
        def _ref(m, x, y, c):
            t = {k: torch.zeros_like(p) for k, p in m.named_parameters()}
            for i in range(len(x)):
                g = torch.autograd.grad(F.cross_entropy(m(x[i:i + 1]), y[i:i + 1]), list(m.parameters())); n = math.sqrt(sum(v.pow(2).sum().item() for v in g))
                for k, v in zip(t, g): t[k] += v * min(1, c / n) / len(x)
            return t
        def test_loose():
            "With a huge limit it equals the normal gradient"
            m, x, y = _s(); r = sol.private_grad(m, x, y, 1e6); g = torch.autograd.grad(F.cross_entropy(m(x), y), list(m.parameters())); [close(r[k], v) for (k, _), v in zip(m.named_parameters(), g)]
        def test_clip():
            "Each example is clipped as a whole"
            m, x, y = _s(); r, e = sol.private_grad(m, x, y, .5), _ref(m, x, y, .5); [close(r[k], e[k], k) for k in e]
        def test_bound():
            "One extreme example cannot dominate"
            m, x, y = _s(); a = sol.private_grad(m, x, y, .1); x2 = x.clone(); x2[0] *= 1000; b = sol.private_grad(m, x2, y, .1); d = math.sqrt(sum((a[k] - b[k]).pow(2).sum().item() for k in a)); assert d <= .2 / 12 + 1e-4, f"one example moved the result by {d:.4f}, at most {.2 / 12:.4f} is possible"
        """,
        """
        from torch.func import functional_call, grad, vmap

        def private_grad(model, x, y, clip):
            params = {k: p.detach() for k, p in model.named_parameters()}

            def loss(params, xi, yi):
                return F.cross_entropy(functional_call(model, params, xi[None]), yi[None])

            g = vmap(grad(loss), (None, 0, 0))(params, x, y)
            size = sum(v.flatten(1).pow(2).sum(1) for v in g.values()).sqrt()
            factor = (clip / (size + 1e-12)).clamp(max=1)
            return {k: torch.einsum("n,n...->...", factor, v) / len(x) for k, v in g.items()}
        """, ["The lab contains almost everything. Look at `loss_of_one` and `vmap`.", "One length per example, over all parameters: sum up the squares first, then take the root.", "`torch.einsum(\"n,n...->...\", factor, v)` scales each example and adds them up."]),
]),
quest("speed", "Where does the time go?", 16, [
    lab("The price of a loop", "10,000 rows, one dot product each. Once with a Python loop, once as a single operation.",
        "How much faster is the single operation?", ["About 3 times", "About 20 times", "More than 100 times"], 2,
        "The maths is tiny, but every PyTorch call costs a few microseconds of overhead. 10,000 calls pay it 10,000 times. If your GPU sits at 20 %, look for a loop like this first.",
        """
        import time
        x, w = torch.randn(10_000, 64), torch.randn(64)

        def clock(f, n):                       # best of n, because the first run always warms up
            best = 1e9
            for _ in range(n):
                t = time.perf_counter(); f(); best = min(best, time.perf_counter() - t)
            return best

        loop = clock(lambda: torch.stack([row @ w for row in x]), 3)
        once = clock(lambda: x @ w, 20)
        print(f"loop {loop * 1000:.2f} ms, at once {once * 1000:.4f} ms: {loop / once:.0f} times faster")
        """),
    card("The checklist of the impatient", """
        In this order. Measure after each step, and stop when it is fast enough:

        - **loops** over examples or tokens → one tensor operation
        - `.item()` or `print(loss)` in every step → the GPU has to stop and wait. Do it every 50 steps
        - data created on the CPU → create it on the GPU: `device=x.device`
        - float32 → `torch.autocast` with bfloat16
        - then `torch.compile(model)`, which merges many small operations"""),
    choice("Your GPU shows 25 % load. A training step takes 200 ms, of which 150 ms pass **before** the forward pass begins. What do you fix?", ["Use a bigger model", "The data loading: more workers, tokenise once beforehand", "Turn on `torch.compile`", "Use bfloat16"], 1,
        "A faster model would only shrink the 50 ms. Always speed up the largest block first. That is Amdahl's law, and it protects you from days of clever, useless work."),
    code("Measure honestly", """
        Write `profile(steps, repeats=5)`: `steps` is a dict name → function without arguments. Return a dict name → **share** of the total time (numbers between 0 and 1, sum 1).

        - run all functions in order, `repeats` times, and use the **median** per function
        - before the measurement, run every function once as a warm-up that does not count
        - on a GPU, wait for unfinished work before you read the clock: `torch.cuda.synchronize()`""",
        """
        import time

        def now():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return time.perf_counter()

        def profile(steps, repeats=5):
            ...
        """,
        """
        import time as _t
        def test_share():
            "The shares are right"
            r = sol.profile({"a": lambda: _t.sleep(.03), "b": lambda: _t.sleep(.09)}); assert abs(sum(r.values()) - 1) < 1e-6 and abs(r["b"] - .75) < .08, r
        def test_warm():
            "A slow first call does not count"
            c = []
            def f(): c.append(1); _t.sleep(.3 if len(c) == 1 else .02)
            r = sol.profile({"f": f, "g": lambda: _t.sleep(.02)}, 5); assert abs(r["f"] - .5) < .15, r; assert len(c) == 6, f"called {len(c)} times, expected 1 + 5"
        def test_median():
            "One hiccup does not matter"
            c = []
            def f(): c.append(1); _t.sleep(.4 if len(c) == 4 else .02)
            r = sol.profile({"f": f, "g": lambda: _t.sleep(.02)}, 5); assert abs(r["f"] - .5) < .15, r
        """,
        """
        import time

        def now():
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            return time.perf_counter()

        def profile(steps, repeats=5):
            for f in steps.values():
                f()
            times = {name: [] for name in steps}
            for _ in range(repeats):
                for name, f in steps.items():
                    start = now()
                    f()
                    times[name].append(now() - start)
            median = {name: sorted(t)[len(t) // 2] for name, t in times.items()}
            total = sum(median.values())
            return {name: m / total for name, m in median.items()}
        """, ["First a warm-up round, then the measured rounds. Keep a list of times per name.", "Median: sort, take the middle one."], xp=40),
]),
quest("resume", "Pull the plug", 16, [
    choice("Your run dies at step 5,000. You saved only `model.state_dict()`. You load it and go on. The loss jumps up. Why?", ["The weights were saved wrongly", "Adam's averages and the learning-rate position are gone, so the optimiser starts cold", "PyTorch rounds when saving", "The model has to be trained from scratch"], 1,
        "A run is more than its weights: optimiser, schedule, random generators and the position in the data all belong to it. On a cluster, machines die every day. Resuming is not a luxury."),
    code("As if nothing had happened", """
        Write `save(path, model, opt, sched, step)` and `load(path, model, opt, sched)` → step.

        The test trains 20 steps in one go, and 10 + crash + 10 with new objects. The weights must be **bit for bit** identical, even with dropout and random data. So the state of the random generator has to come along.

        Write safely: first into `path + ".tmp"`, then `os.replace`. A crash while saving must not destroy the old checkpoint.""",
        """
        import os

        def save(path, model, opt, sched, step):
            ...

        def load(path, model, opt, sched):
            ...
        """,
        """
        import os as _os, tempfile
        def _new():
            m = nn.Sequential(nn.Linear(4, 16), nn.ReLU(), nn.Dropout(.3), nn.Linear(16, 1)); o = torch.optim.AdamW(m.parameters(), .01); return m, o, torch.optim.lr_scheduler.CosineAnnealingLR(o, 20)
        def _run(m, o, s, n):
            for _ in range(n): o.zero_grad(); (m(torch.randn(8, 4)) - 1).pow(2).mean().backward(); o.step(); s.step()
        def test_exact():
            "Bit for bit the same as without the crash"
            with tempfile.TemporaryDirectory() as d:
                p = _os.path.join(d, "c.pt"); seed(SEED); a = _new(); _run(*a, 20); seed(SEED); b = _new(); _run(*b, 10); sol.save(p, *b, 10); seed(99); c = _new(); torch.randn(7); k = sol.load(p, *c); assert k == 10, f"load returned {k}"; _run(*c, 10)
                for x, y in zip(a[0].parameters(), c[0].parameters()): assert torch.equal(x, y), f"the weights differ by up to {(x - y).abs().max().item():.2g}. What is still missing in your checkpoint?"
        def test_atomic():
            "A crash while saving keeps the old checkpoint"
            with tempfile.TemporaryDirectory() as d:
                p = _os.path.join(d, "c.pt"); m = _new(); sol.save(p, *m, 3); old = open(p, "rb").read(); real = torch.save
                def broken(obj, f, *a, **k):
                    name = f if isinstance(f, (str, _os.PathLike)) else f.name
                    open(name, "wb").write(b"half"); raise OSError("disk full")
                torch.save = broken
                try: sol.save(p, *m, 4)
                except OSError: pass
                finally: torch.save = real
                assert open(p, "rb").read() == old, "the old checkpoint is destroyed"
        """,
        """
        import os

        def save(path, model, opt, sched, step):
            state = {
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "rng": torch.get_rng_state(),
                "step": step,
            }
            torch.save(state, path + ".tmp")
            os.replace(path + ".tmp", path)

        def load(path, model, opt, sched):
            state = torch.load(path)
            model.load_state_dict(state["model"])
            opt.load_state_dict(state["opt"])
            sched.load_state_dict(state["sched"])
            torch.set_rng_state(state["rng"])
            return state["step"]
        """, ["Model, optimiser and scheduler all have `state_dict()` and `load_state_dict()`.", "`torch.get_rng_state()` and `torch.set_rng_state(…)`. On a GPU you would also need `torch.cuda.get_rng_state_all()`."]),
]),
quest("boss", "Boss: Twenty times faster", 45, [
    code("Right, but painfully slow", """
        A colleague left you this file. Every function is **correct**. Every function is terribly slow.

        Rewrite all three. Same results, at least **20 times faster** each.

        - `moving_average(x, w)`: mean of the last `w` values (fewer at the start). x: (N,)
        - `confusion(pred, y, C)`: table (C, C), entry [i, j] = how often class i was predicted as j
        - `train(X, Y, w, steps, lr, batch)`: softmax regression with plain SGD. Returns the final weights and the loss of every step

        Tip: read what it computes, write it down as a formula, then forget the old code.""",
        """
        def moving_average(x, w):
            out = []
            for i in range(len(x)):
                window = x[max(0, i - w + 1) : i + 1]
                out.append(window.sum() / len(window))
            return torch.stack(out)

        def confusion(pred, y, C):
            table = torch.zeros(C, C, dtype=torch.long)
            for i in range(len(y)):
                table[y[i], pred[i]] += 1
            return table

        def train(X, Y, w, steps, lr, batch):
            w = w.clone().requires_grad_()
            history = []
            for step in range(steps):
                loss = 0
                for i in range(step * batch, (step + 1) * batch):
                    row, target = X[i % len(X)], Y[i % len(X)]
                    scores = torch.stack([(row * w[:, c]).sum() for c in range(w.shape[1])])
                    loss = loss - scores.log_softmax(0)[target] / batch
                loss.backward()
                with torch.no_grad():
                    w -= lr * w.grad
                    w.grad = None
                history.append(loss.item())
            return w.detach(), history
        """,
        """
        import time as _t
        def _ma(x, w): return torch.stack([x[max(0, i - w + 1):i + 1].sum() / (min(i, w - 1) + 1) for i in range(len(x))])
        def _co(p, y, C):
            t = torch.zeros(C, C, dtype=torch.long)
            for i in range(len(y)): t[y[i], p[i]] += 1
            return t
        def _tr(X, Y, w, steps, lr, batch):
            w = w.clone().requires_grad_(); h = []
            for s in range(steps):
                l = 0
                for i in range(s * batch, (s + 1) * batch): r, t = X[i % len(X)], Y[i % len(X)]; l = l - torch.stack([(r * w[:, c]).sum() for c in range(w.shape[1])]).log_softmax(0)[t] / batch
                l.backward()
                with torch.no_grad(): w -= lr * w.grad; w.grad = None
                h.append(l.item())
            return w.detach(), h
        def _race(slow, fast, args):
            t = _t.perf_counter(); a = slow(*args); ts = _t.perf_counter() - t; tf = 1e9
            for _ in range(5): t = _t.perf_counter(); b = fast(*args); tf = min(tf, _t.perf_counter() - t)
            return a, b, ts / tf
        def _fast(r): assert r >= 20, f"right, but only {r:.0f} times faster"; return f"{r:.0f} times faster"
        def test_average():
            "moving_average: same result, 20 times faster"
            a, b, r = _race(_ma, sol.moving_average, (torch.randn(20000), 50)); close(b, a, tol=1e-3); close(sol.moving_average(torch.tensor([2., 4., 6.]), 2), [2., 3., 5.]); return _fast(r)
        def test_confusion():
            "confusion: same result, 20 times faster"
            a, b, r = _race(_co, sol.confusion, (torch.randint(9, (20000,)), torch.randint(10, (20000,)), 10)); close(b, a); return _fast(r)
        def test_train():
            "train: same weights and losses, 20 times faster"
            X, w = torch.randn(500, 12), torch.randn(12, 8) * .1; Y = (X @ torch.randn(12, 8)).argmax(1); a, b, r = _race(_tr, sol.train, (X, Y, w, 40, .5, 64)); close(b[0], a[0], "weights", 1e-3); assert len(b[1]) == 40; close(torch.tensor([float(v) for v in b[1]]), torch.tensor(a[1]), "losses", 1e-3); return _fast(r)
        def test_input():
            "train leaves the start weights alone"
            X, w = torch.randn(50, 3), torch.zeros(3, 2); sol.train(X, (X[:, 0] > 0).long(), w, 3, .5, 8); close(w, torch.zeros(3, 2))
        """,
        """
        def moving_average(x, w):
            total = F.pad(x.double().cumsum(0), (1, 0))
            end = torch.arange(1, len(x) + 1)
            start = (end - w).clamp(min=0)
            return ((total[end] - total[start]) / (end - start)).to(x.dtype)

        def confusion(pred, y, C):
            return torch.bincount(y * C + pred, minlength=C * C).view(C, C)

        def train(X, Y, w, steps, lr, batch):
            w = w.clone()
            onehot = F.one_hot(Y, w.shape[1]).to(w.dtype)
            history = []
            for step in range(steps):
                idx = torch.arange(step * batch, (step + 1) * batch) % len(X)
                x, t = X[idx], onehot[idx]
                logp = (x @ w).log_softmax(1)
                history.append(-(logp * t).sum() / batch)
                w -= lr * x.T @ (logp.exp() - t) / batch
            return w, torch.stack(history).tolist()
        """, ["Moving average: with a running total (`cumsum`), each window is one subtraction.", "Confusion: turn each pair into a single number, y·C + pred. Then count numbers with `torch.bincount`.", "Train: `X[idx] @ w` gives all scores of the batch at once. `F.cross_entropy` does the rest."], timeout=120),
], boss=True),
])
