from ..dsl import *

world("tensors", "Tensors", "Make PyTorch feel like your native language.", "PyTorch fluency", [
quest("shapes", "Shape shifter", 10, [
    card("Broadcasting in one rule", """
        Line up shapes **from the right**. Two dims match if they are equal, or one of them is 1 (or missing).
        A dim of size 1 is stretched for free, no copying.

        This one rule replaces most of the loops you would otherwise write.""",
        "a = torch.zeros(5, 1, 3)\nb = torch.zeros(   4, 3)\n(a + b).shape   # (5, 4, 3)"),
    choice("`x` has shape (32, 10) and `m = x.mean(1)`. What does `x - m` do?",
        ["Subtracts each row's mean", "Raises an error", "Subtracts each column's mean", "Returns shape (32, 32, 10)"], 1,
        "`m` is (32,). Aligned from the right, 32 meets 10: error. You want `x.mean(1, keepdim=True)`, shape (32, 1). Beware: with a square `x` there is no error, just silently wrong numbers."),
    code("Every pair at once", """
        Write `pairwise_sq_dists(x, y)`.

        - `x`: (N, D), `y`: (M, D)
        - returns (N, M): squared Euclidean distance between every row of `x` and every row of `y`
        - no Python loops, no `cdist`""",
        """
        def pairwise_sq_dists(x, y):
            ...
        """,
        """
        def test_small():
            "Correct on a hand-checkable case"
            x = torch.tensor([[0., 0.], [1., 2.]]); y = torch.tensor([[3., 4.], [1., 2.], [0., 1.]])
            close(sol.pairwise_sq_dists(x, y), [[25., 5., 1.], [8., 0., 2.]])
        def test_shapes():
            "Works when N, M and D all differ"
            x, y = torch.randn(7, 5), torch.randn(3, 5)
            close(sol.pairwise_sq_dists(x, y), torch.cdist(x, y) ** 2, tol=1e-3)
        def test_fast():
            "No loops: 1500 x 1500 in well under a second"
            import time; x = torch.randn(1500, 16); sol.pairwise_sq_dists(x, x); t = time.time()
            sol.pairwise_sq_dists(x, x)
            assert time.time() - t < 1.0, "too slow, is there a loop?"
        def test_stretch_memory():
            "Bonus: never build the (N, M, D) tensor"
            x = torch.randn(6000, 768)
            peak = []
            from torch.utils._python_dispatch import TorchDispatchMode
            class Spy(TorchDispatchMode):
                def __torch_dispatch__(self, f, types, args=(), kw=None):
                    out = f(*args, **(kw or {}))
                    if isinstance(out, torch.Tensor): peak.append(out.numel())
                    return out
            small = x[:300]
            with Spy(): sol.pairwise_sq_dists(small, small)
            assert max(peak) < 300 * 768 * 2, "an intermediate tensor had N*M*D elements. Expand (x-y)^2 on paper first."
        """,
        """
        def pairwise_sq_dists(x, y):
            # (x-y)^2 = x^2 + y^2 - 2xy
            return (x**2).sum(1)[:, None] + (y**2).sum(1)[None, :] - 2 * x @ y.T
        """,
        ["You need every row of `x` to meet every row of `y`. Which axis of size 1 would you insert, and where?",
         "`x[:, None, :]` is (N, 1, D). What happens when you subtract `y`?",
         "For the bonus: expand (x − y)² into three terms. Two depend on one input only, the third is a matrix product."],
        forbid=["cdist", "pairwise_distance"]),
]),
quest("views", "Views lie", 12, [
    lab("Who owns the memory?", "`view`, slicing and `.T` return a *window* on the same memory. Commit before you run.",
        "After this code runs, what is `a[0, 1]`?", ["1", "99", "It raises an error", "3"], 1,
        "`b` is a view of `a` and `b.T` is a view of `b`. All three share one buffer, so writing through one changes all. Need independence? `.clone()`.",
        """
        a = torch.arange(6).view(2, 3)
        b = a[:, :2]
        b.T[1, 0] = 99
        print(a)
        print("same memory:", a.storage().data_ptr() == b.storage().data_ptr())
        print("strides  a:", a.stride(), "  a.T:", a.T.stride())
        """),
    choice("`x.transpose(1, 2).view(B, -1)` crashes, `.reshape(B, -1)` works. Why?",
        ["`view` cannot change the number of dims", "`reshape` runs on the GPU", "After a transpose the elements are not laid out contiguously, so `reshape` has to copy", "`transpose` returns a copy"], 2,
        "`view` only changes strides. If no stride pattern can express the new shape, it refuses; `reshape` quietly copies."),
    code("The batch that feeds every LLM", """
        Language models train on random windows of one very long id stream.

        Write `windows(ids, starts, block)`:
        - `ids`: (N,) long, `starts`: (B,) start positions
        - returns `(x, y)`, both (B, block). `y` is `x` shifted one step into the future
        - no loops: use indexing with a 2-D index tensor""",
        """
        def windows(ids, starts, block):
            ...
        """,
        """
        def test_values():
            "x starts at each position, y is one step ahead"
            x, y = sol.windows(torch.arange(100) * 10, torch.tensor([0, 7, 50]), 4)
            close(x, [[0, 10, 20, 30], [70, 80, 90, 100], [500, 510, 520, 530]])
            close(y, [[10, 20, 30, 40], [80, 90, 100, 110], [510, 520, 530, 540]])
        def test_fast():
            "4096 windows of 1024 without a loop"
            import time; ids = torch.arange(1_000_000); s = torch.randint(900_000, (4096,)); sol.windows(ids, s, 1024); t = time.time()
            x, y = sol.windows(ids, s, 1024)
            assert x.shape == (4096, 1024) and time.time() - t < .5, "too slow, is there a loop?"
        def test_independent():
            "Editing x must not corrupt the dataset"
            ids = torch.arange(50); x, _ = sol.windows(ids, torch.tensor([3]), 5); x += 1
            close(ids, torch.arange(50))
        """,
        """
        def windows(ids, starts, block):
            idx = starts[:, None] + torch.arange(block, device=starts.device)
            return ids[idx], ids[idx + 1]
        """,
        ["Build a (B, block) tensor of *positions* first. Then index once.",
         "Broadcast `starts` as a column against `torch.arange(block)` as a row."]),
]),
quest("autograd", "The gradient tape", 20, [
    card("What autograd records", """
        Every op on a tensor with `requires_grad` adds a node to a graph: *who made me, and what is my local derivative?*
        `.backward()` walks that graph in reverse and **adds** into each leaf's `.grad`.

        Adds. Not replaces."""),
    lab("Backward, twice", "The same loss, computed and backpropagated two times, with nothing in between.",
        "d(w²)/dw at w = 3 is 6. What does the second print show?", ["6", "0", "Error: graph already freed", "12"], 3,
        "Gradients accumulate. That is why loops call `zero_grad()`, and also why you can simulate a big batch with several small ones. (Error would be right if you called backward twice on the *same* loss.)",
        """
        w = torch.tensor(3.0, requires_grad=True)
        (w ** 2).backward(); print(w.grad)
        (w ** 2).backward(); print(w.grad)
        """),
    code("Build autograd", """
        Forty lines that explain all of deep learning. Write a scalar `Value` class:

        - `Value(data)` with `.data` and `.grad` (starts at 0.0)
        - supports `+`, `*` (Value or plain number, either side) and `.tanh()`
        - `.backward()` fills `.grad` of every ancestor via the chain rule

        Pure Python. No torch.""",
        """
        import math

        class Value:
            def __init__(self, data, parents=()):
                self.data = data
                self.grad = 0.0
                ...
        """,
        """
        def _v(x): return sol.Value(x)
        def test_forward():
            "Forward values are right, including 2 * v and v + 1"
            a, b = _v(2.), _v(-3.)
            assert abs((a * b + 10 + 2 * a).data - 8) < 1e-9
            assert abs(_v(.5).tanh().data - math.tanh(.5)) < 1e-9
        def test_chain():
            "Chain rule through a tiny neuron"
            w, x, b = _v(.7), _v(-1.3), _v(.4); (w * x + b).tanh().backward()
            tw, tb = torch.tensor(.7, requires_grad=True), torch.tensor(.4, requires_grad=True)
            torch.tanh(tw * -1.3 + tb).backward()
            close(w.grad, tw.grad); close(b.grad, tb.grad)
        def test_reuse():
            "A value used twice receives both contributions"
            a = _v(3.); (a * a + a).backward(); close(a.grad, 7.)
        def test_diamond():
            "Order matters: a node waits until all of its children are done"
            a = _v(1.5); b = a * 2; c = b + a; d = c * b; (d + c).backward()
            t = torch.tensor(1.5, requires_grad=True); B = t * 2; C = B + t; (C * B + C).backward()
            close(a.grad, t.grad, "a.grad")
        def test_stretch_deep():
            "Bonus: a chain of 5000 nodes, without hitting the recursion limit"
            a = _v(1.); x = a
            for _ in range(5000): x = x + 0.0
            x.backward(); close(a.grad, 1.)
        """,
        """
        import math

        class Value:
            def __init__(self, data, parents=()):
                self.data, self.grad = data, 0.0
                self.parents = parents            # pairs (parent, local derivative)

            def __add__(self, o):
                o = o if isinstance(o, Value) else Value(o)
                return Value(self.data + o.data, ((self, 1.0), (o, 1.0)))

            def __mul__(self, o):
                o = o if isinstance(o, Value) else Value(o)
                return Value(self.data * o.data, ((self, o.data), (o, self.data)))

            __radd__, __rmul__ = __add__, __mul__

            def tanh(self):
                t = math.tanh(self.data)
                return Value(t, ((self, 1 - t * t),))

            def backward(self):
                order, seen, stack = [], set(), [(self, False)]
                while stack:                      # iterative post-order = topological order
                    v, expanded = stack.pop()
                    if expanded:
                        order.append(v)
                    elif id(v) not in seen:
                        seen.add(id(v))
                        stack.append((v, True))
                        stack.extend((p, False) for p, _ in v.parents)
                self.grad = 1.0
                for v in reversed(order):
                    for p, local in v.parents:
                        p.grad += v.grad * local
        """,
        ["Let every new Value remember its parents and the local derivative with respect to each one.",
         "For `c = a * b`: dc/da is `b.data`, dc/db is `a.data`. Backward does `parent.grad += c.grad * local`.",
         "Visit nodes in reverse topological order: collect them with a depth-first search (parents before the node), then reverse the list."],
        forbid=["torch", "autograd"]),
]),
quest("traps", "Memory detective", 8, [
    code("The run that dies after an hour", """
        A colleague's job runs out of memory after thousands of steps. The maths is right; the bookkeeping is not.

        Fix `train_steps` so memory stays flat. It must still return the average loss as a plain float and still update `model`.""",
        """
        def train_steps(model, opt, batches):
            total = 0
            for x, y in batches:
                loss = F.mse_loss(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total = total + loss
            return total / len(batches)
        """,
        """
        def _run():
            m = nn.Linear(4, 1); o = torch.optim.SGD(m.parameters(), .1); before = m.weight.clone()
            out = sol.train_steps(m, o, [(torch.randn(8, 4), torch.randn(8, 1)) for _ in range(5)])
            return m, before, out
        def test_float():
            "Returns a Python float"
            _, _, out = _run(); assert isinstance(out, float), f"got {type(out).__name__}"
        def test_value():
            "The average is correct"
            m = nn.Linear(1, 1, bias=False); nn.init.ones_(m.weight); o = torch.optim.SGD(m.parameters(), 0.)
            close(sol.train_steps(m, o, [(torch.ones(1, 1), torch.zeros(1, 1)), (torch.ones(1, 1) * 3, torch.zeros(1, 1))]), 5.)
        def test_trains():
            "The model still learns"
            m, b, _ = _run(); assert not torch.equal(m.weight, b)
        def test_flat():
            "No graph survives between steps"
            import weakref, gc
            refs = []; orig = F.mse_loss
            def spy(*a, **k):
                l = orig(*a, **k); refs.append(weakref.ref(l)); return l
            F.mse_loss = spy
            try:
                class B(list):
                    def __iter__(s):
                        for i in range(6):
                            gc.collect(); alive = sum(r() is not None for r in refs)
                            assert alive <= 1, "old losses, and their graphs, are still alive"
                            yield torch.randn(2, 4), torch.randn(2, 1)
                    def __len__(s): return 6
                m = nn.Linear(4, 1); sol.train_steps(m, torch.optim.SGD(m.parameters(), .1), B())
            finally: F.mse_loss = orig
        """,
        """
        def train_steps(model, opt, batches):
            total = 0.0
            for x, y in batches:
                loss = F.mse_loss(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item()   # a number, not a tensor that drags its graph along
            return total / len(batches)
        """,
        ["What does `total` hold on to after step 1000?", "A tensor with a `grad_fn` keeps everything that created it alive."], debug=True),
    choice("You time a GPU matmul with `time.time()` before and after: 0.05 ms. Suspiciously fast. Why?",
        ["The result was cached", "GPU ops are asynchronous: you timed the launch, not the work", "Small matmuls run on the CPU", "`time.time()` is too coarse"], 1,
        "PyTorch queues GPU work and returns at once. Call `torch.cuda.synchronize()` before reading the clock. Fake speedups in papers have come from exactly this."),
]),
quest("boss", "Boss: No training wheels", 20, [
    code("Linear regression, bare hands", """
        Write `fit(X, y)` and return `(w, b)`.

        - `X`: (N, D), `y`: (N,). The true relation is linear with a little noise
        - learn by **gradient descent with autograd**, using raw tensors only
        - careful: feature scales differ a lot between columns

        Hidden data, 20 seconds.""",
        """
        def fit(X, y):
            ...
            return w, b
        """,
        """
        def _data(n, d, scales):
            X = torch.randn(n, d) * torch.tensor(scales) + torch.arange(d); w = torch.randn(d) / torch.tensor(scales) * 2
            return X, X @ w + 1.7 + .05 * torch.randn(n), w
        def _r2(X, y, w, b): return 1 - ((X @ w + b - y) ** 2).mean() / y.var()
        def test_easy():
            "Well-scaled features: R² above 0.99"
            X, y, _ = _data(400, 3, [1., 1., 1.]); w, b = sol.fit(X, y); r = _r2(X, y, w.detach(), b).item()
            assert r > .99, f"R² = {r:.3f}"
        def test_badly_scaled():
            "Scales from 0.01 to 100: R² above 0.99"
            X, y, _ = _data(400, 4, [.01, 1., 10., 100.]); w, b = sol.fit(X, y); r = _r2(X, y, w.detach(), b).item()
            assert r > .99, f"R² = {r:.3f}. Your w and b must apply to the original X."
        def test_generalises():
            "Recovers the true weights, not just a low training error"
            X, y, tw = _data(1000, 3, [1., 5., .2]); w, _ = sol.fit(X, y); close(w.detach().flatten(), tw, "weights", tol=.06)
        """,
        """
        def fit(X, y):
            mu, sd = X.mean(0), X.std(0)
            Z = (X - mu) / sd                       # condition the problem first
            w = torch.zeros(X.shape[1], requires_grad=True)
            b = torch.zeros((), requires_grad=True)
            for _ in range(1500):
                loss = ((Z @ w + b - y) ** 2).mean()
                loss.backward()
                with torch.no_grad():
                    for p in (w, b):
                        p -= 0.1 * p.grad
                        p.grad = None
            w = w.detach() / sd                     # undo the scaling
            return w, b.detach() - (w * mu).sum()
        """,
        ["If one learning rate is too big for one column and too small for another, change the columns.",
         "You trained on standardised inputs. Which `w` and `b` give the same predictions on raw inputs?"],
        forbid=["optim", "Linear", "lstsq", "pinv", "inv", "solve", "linalg", "inverse", "pinverse"], timeout=20),
], boss=True),
])
