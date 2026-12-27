from ..dsl import *

world("learning", "Learning machines", "Loss, gradients, optimisers: why training works, and why it breaks.", "Optimisation", [
quest("loss", "Surprise, measured", 15, [
    card("Cross-entropy is surprise", """
        The model gives the right answer probability *p*. The loss is **−log p**.

        Certain and right: 0. A coin flip: 0.69. Confidently wrong: huge.
        Every LLM is pre-trained on this one number.""", widget="softmax"),
    number("A fresh model with a vocabulary of 100 tokens knows nothing. What loss should you see at step 0?", 4.605,
        "Uniform guess: −ln(1/100) = ln 100 = 4.605. Check this at every run. A higher first loss means a bad init, a lower one means a leak."),
    code("Cross-entropy that never explodes", """
        Write `cross_entropy(logits, targets)`, averaged over the batch.

        - `logits`: (N, C), `targets`: (N,) class ids
        - must stay finite for logits like 1000
        - build it from basic ops""",
        """
        def cross_entropy(logits, targets):
            ...
        """,
        """
        def test_matches():
            "Matches PyTorch on random logits"
            l, t = torch.randn(64, 10) * 3, torch.randint(10, (64,)); close(sol.cross_entropy(l, t), F.cross_entropy(l, t))
        def test_big():
            "Finite and right with logits of ±1000"
            l = torch.tensor([[1000., 0., -1000.], [0., 1000., 0.]]); t = torch.tensor([0, 2]); close(sol.cross_entropy(l, t), 500., tol=.01)
        def test_grad():
            "Gradients flow and match"
            l, t = torch.randn(8, 5, requires_grad=True), torch.randint(5, (8,)); sol.cross_entropy(l, t).backward(); g = l.grad.clone()
            l.grad = None; F.cross_entropy(l, t).backward(); close(g, l.grad)
        def test_stretch_ignore():
            "Bonus: targets equal to -100 are ignored in the average"
            l, t = torch.randn(6, 5), torch.tensor([1, -100, 3, -100, 0, 2]); close(sol.cross_entropy(l, t), F.cross_entropy(l, t))
        """,
        """
        def cross_entropy(logits, targets):
            keep = targets != -100
            logits, targets = logits[keep], targets[keep]
            m = logits.max(1, keepdim=True).values
            logp = logits - m - (logits - m).exp().sum(1, keepdim=True).log()
            return -logp[torch.arange(len(targets)), targets].mean()
        """,
        ["`exp(1000)` is infinity. Softmax does not change if you subtract a constant from a row. Which constant helps?",
         "Stay in log space: log p = logit − log Σ exp(logits). Do the max trick inside the sum.",
         "Pick one entry per row with `logp[torch.arange(N), targets]`."],
        forbid=["cross_entropy_loss", "log_softmax", "logsumexp", "nll_loss", "CrossEntropyLoss", "softmax", "F"]),
]),
quest("backprop", "Backprop by hand", 12, [
    choice("You nudge one logit up a little. How does cross-entropy respond, for a class that is **not** the target?",
        ["Loss rises by about p(class) per unit", "Loss falls by about p(class) per unit", "No change, only the target logit matters", "Loss rises by 1 − p(class) per unit"], 0,
        "The gradient is p − 1[target]. Wrong classes are pushed down in proportion to the probability they stole."),
    code("The most-used gradient on Earth", """
        For softmax followed by mean cross-entropy, write the gradient **with respect to the logits**, by formula.

        `ce_grad(logits, targets)` → same shape as `logits`. No autograd. Derive it on paper first: two lines.""",
        """
        def ce_grad(logits, targets):
            ...
        """,
        """
        def _true(l, t):
            l = l.clone().requires_grad_(); F.cross_entropy(l, t).backward(); return l.grad
        def test_matches():
            "Equals autograd on random inputs"
            l, t = torch.randn(16, 7), torch.randint(7, (16,)); close(sol.ce_grad(l, t), _true(l, t), tol=1e-5)
        def test_rows():
            "Every row sums to zero"
            g = sol.ce_grad(torch.randn(4, 9), torch.randint(9, (4,))); close(g.sum(1), torch.zeros(4), tol=1e-5)
        def test_pure():
            "Does not modify its input"
            l = torch.randn(3, 4); c = l.clone(); sol.ce_grad(l, torch.tensor([0, 1, 2])); close(l, c)
        """,
        """
        def ce_grad(logits, targets):
            g = logits.softmax(1)
            g[torch.arange(len(targets)), targets] -= 1
            return g / len(targets)
        """,
        ["Loss = −z_t + log Σ exp(z). Differentiate each term with respect to z_j.", "The second term gives the softmax. The first gives −1, for one entry only.", "Do not forget the mean over the batch."],
        forbid=["backward", "grad", "autograd", "requires_grad"]),
]),
quest("momentum", "Two tricks before Adam", 14, [
    card("Remember and rescale", """
        Plain descent has two problems. Each has a one-line fix:

        - it zigzags → **momentum**: follow a running average of the slopes, like a heavy ball
        - some weights have huge slopes, others tiny ones → **RMS**: divide each slope by its own typical size

        Adam is both together, plus one correction. You build the parts here, and Adam next.""",
        formula=[("v", "The memory: a running average of the slopes."), (" ← ", None), ("β·v", "Keep most of the old memory. β is often 0.9."), (" + ", None), ("(1−β)·g", "Mix in a little of the new slope g."), ("     ", None), ("w ← w − lr·v", "Then step along the memory instead of the raw slope.")]),
    number("The memory starts at 0, β = 0.9, and the slope is always 1. What is v after **2** steps?", .19, "Step 1: 0.9·0 + 0.1·1 = 0.1. Step 2: 0.9·0.1 + 0.1·1 = 0.19. The true average is 1, so early on v is far too small. Adam's *bias correction* repairs exactly this: 0.19 / (1 − 0.9²) = 1.", .005),
    code("One step each", """
        Both functions get tensors and return **new** ones, without changing the input.

        - `momentum_step(w, g, v, lr, beta)` → `(w, v)`: v ← β·v + (1−β)·g, then w ← w − lr·v
        - `rms_step(w, g, s, lr, beta, eps=1e-8)` → `(w, s)`: s ← β·s + (1−β)·g², then w ← w − lr·g / (√s + eps)""",
        """
        def momentum_step(w, g, v, lr, beta):
            v = ...
            w = ...
            return w, v

        def rms_step(w, g, s, lr, beta, eps=1e-8):
            s = ...
            w = ...
            return w, s
        """,
        """
        def test_momentum():
            "momentum_step"
            w, v = sol.momentum_step(torch.tensor([1., 1.]), torch.tensor([1., -2.]), torch.tensor([0., 1.]), .5, .9); close(v, [.1, .7]); close(w, [.95, .65])
        def test_rms():
            "rms_step: a slope of 100 and one of 0.01 move equally far"
            w, s = sol.rms_step(torch.zeros(2), torch.tensor([100., .01]), torch.zeros(2), .1, .9); close(s, [1000., 1e-5]); assert abs(w[0] - w[1]) < 1e-4, w
        def test_valley():
            "Both reach the floor of a valley"
            for f, lr in ((sol.momentum_step, .1), (sol.rms_step, .01)):
                w, m = torch.tensor([3., -2.]), torch.zeros(2)
                for _ in range(1500): w, m = f(w, 2 * w, m, lr, .9)
                assert w.abs().max() < .05, f"{w.tolist()} is still far from 0"
        def test_pure():
            "The inputs stay unchanged"
            w, g, v = torch.ones(2), torch.ones(2), torch.ones(2); sol.momentum_step(w, g, v, .1, .9); sol.rms_step(w, g, v, .1, .9); close(torch.stack([w, g, v]), torch.ones(3, 2))
        """,
        """
        def momentum_step(w, g, v, lr, beta):
            v = beta * v + (1 - beta) * g
            w = w - lr * v
            return w, v

        def rms_step(w, g, s, lr, beta, eps=1e-8):
            s = beta * s + (1 - beta) * g ** 2
            w = w - lr * g / (s.sqrt() + eps)
            return w, s
        """, ["Type the formulas from the task from left to right.", "`w -= …` changes the original tensor. `w = w - …` makes a new one."], xp=40),
]),
quest("optim", "Descent", 18, [
    card("Play the valley", """
        A long, narrow valley: steep across, almost flat along. Real loss surfaces look like this everywhere.

        Drag the learning rate and momentum. Find the value where it tips from *slow* to *exploding*.""", widget="descent"),
    lab("SGD vs Adam", "Same valley, curvatures 1 and 1000. Both optimisers get a sensible learning rate.",
        "After 200 steps, which one is closer to the minimum?", ["SGD, clearly", "About equal", "Adam, clearly"], 2,
        "SGD's step is capped by the steep direction (above 2/1000 it explodes), so it crawls along the flat one. Adam divides by each coordinate's own gradient scale, so both move at a similar pace.",
        """
        curv = torch.tensor([1.0, 1000.0])
        for name, make in {"sgd": lambda p: torch.optim.SGD([p], lr=1.9e-3),
                           "adam": lambda p: torch.optim.Adam([p], lr=0.05)}.items():
            p = torch.tensor([5.0, 1.0], requires_grad=True)
            opt = make(p)
            for step in range(200):
                loss = 0.5 * (curv * p**2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
                track(step, **{name: math.log10(loss.item() + 1e-12)})
            print(f"{name:5s} final loss {loss.item():.5f}   p = {p.tolist()}")
        # curves show log10(loss). Try SGD with lr=2.1e-3.
        """),
    code("Write AdamW", """
        Write `class AdamW` with `__init__(params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)`, `step()` and `zero_grad()`.

        - bias correction on both moments
        - **decoupled** weight decay: shrink the weights directly, keep it out of the moments
        - skip parameters whose `.grad` is None""",
        """
        class AdamW:
            def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
                self.params = list(params)
                ...

            @torch.no_grad()
            def step(self):
                ...

            def zero_grad(self):
                ...
        """,
        """
        def _pair(steps, **kw):
            import copy
            a = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1)); b = copy.deepcopy(a)
            oa, ob = sol.AdamW(a.parameters(), **kw), torch.optim.AdamW(b.parameters(), **kw)
            for i in range(steps):
                x = torch.randn(16, 4)
                for m, o in ((a, oa), (b, ob)): o.zero_grad(); (m(x) ** 2).mean().backward(); o.step()
            return a, b
        def test_first():
            "First step is right (this is where bias correction shows)"
            a, b = _pair(1, lr=1e-2, weight_decay=0.); [close(p, q, tol=1e-6) for p, q in zip(a.parameters(), b.parameters())]
        def test_many():
            "Still identical to torch.optim.AdamW after 50 steps"
            a, b = _pair(50, lr=1e-2, weight_decay=0.); [close(p, q, tol=2e-5) for p, q in zip(a.parameters(), b.parameters())]
        def test_decay():
            "Weight decay is decoupled"
            a, b = _pair(20, lr=1e-2, weight_decay=.5); [close(p, q, tol=2e-5) for p, q in zip(a.parameters(), b.parameters())]
        def test_none():
            "A parameter without a gradient is left alone"
            p, q = nn.Parameter(torch.ones(2)), nn.Parameter(torch.ones(2)); o = sol.AdamW([p, q], lr=.1); p.sum().backward(); o.step(); close(q, torch.ones(2))
        """,
        """
        class AdamW:
            def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
                self.params = list(params)
                self.lr, self.betas, self.eps, self.wd = lr, betas, eps, weight_decay
                self.m = [torch.zeros_like(p) for p in self.params]
                self.v = [torch.zeros_like(p) for p in self.params]
                self.t = 0

            @torch.no_grad()
            def step(self):
                self.t += 1
                b1, b2 = self.betas
                for p, m, v in zip(self.params, self.m, self.v):
                    if p.grad is None:
                        continue
                    p.mul_(1 - self.lr * self.wd)
                    m.mul_(b1).add_(p.grad, alpha=1 - b1)
                    v.mul_(b2).addcmul_(p.grad, p.grad, value=1 - b2)
                    mhat = m / (1 - b1 ** self.t)
                    vhat = v / (1 - b2 ** self.t)
                    p.sub_(self.lr * mhat / (vhat.sqrt() + self.eps))

            def zero_grad(self):
                for p in self.params:
                    p.grad = None
        """,
        ["Two running averages per parameter: of the gradient, and of its square. Both start at zero, so early on both are too small.",
         "Divide each average by (1 − βᵗ), with t starting at 1.",
         "Decoupled decay: `p *= 1 - lr * wd`, before the Adam update. It never touches the gradient."], forbid=["optim"]),
]),
quest("signal", "Keep the signal alive", 14, [
    lab("Thirty layers deep", "A signal passes through 30 linear + tanh layers. Weights drawn with std 0.5/√n, 1/√n or 5/√n.",
        "What happens to the activations at layer 30 with the smallest init?", ["They saturate at ±1", "They shrink to almost nothing", "They stay about the same", "They turn into NaN"], 1,
        "Each layer multiplies the scale by about 0.5, and 0.5³⁰ is one billionth. The gradient suffers the same fate. Good init, residuals and normalisation all fight this one multiplication.",
        """
        n = 256
        for name, gain in {"small": 0.5, "one": 1.0, "large": 5.0}.items():
            x = torch.randn(512, n)
            for layer in range(30):
                x = torch.tanh(x @ (torch.randn(n, n) * gain / n**0.5))
                track(layer, **{name: math.log10(x.std().item() + 1e-12)})
            print(f"{name:6s} std at layer 30: {x.std().item():.2e}")
        # curves show log10(std)
        """),
    choice("In a residual block, `x + f(x)`, why does the gradient survive 100 layers?",
        ["`f` learns to amplify it", "The `+ x` path passes the gradient through unchanged", "Normalisation resets it", "Residuals make the network shallower"], 1,
        "d(x + f(x))/dx = 1 + f′(x). That 1 is a motorway for gradients."),
    code("LayerNorm", """
        Write `class LayerNorm(nn.Module)` for the last dimension:
        zero mean, unit variance per vector, then a learned scale `weight` (starts at 1) and shift `bias` (starts at 0).""",
        """
        class LayerNorm(nn.Module):
            def __init__(self, dim, eps=1e-5):
                super().__init__()
                ...

            def forward(self, x):
                ...
        """,
        """
        def test_match():
            "Matches nn.LayerNorm on (B, T, D)"
            x = torch.randn(3, 5, 16) * 4 + 2; close(sol.LayerNorm(16)(x), nn.LayerNorm(16)(x))
        def test_small_dim():
            "Right variance convention (visible with D = 4)"
            x = torch.randn(9, 4); close(sol.LayerNorm(4)(x), nn.LayerNorm(4)(x))
        def test_params():
            "Has learnable weight and bias"
            n = {k: tuple(v.shape) for k, v in sol.LayerNorm(8).named_parameters()}; assert n == {"weight": (8,), "bias": (8,)}, f"got {n}"
        def test_constant():
            "A constant vector gives zeros, not NaN"
            close(sol.LayerNorm(4)(torch.full((2, 4), 3.)), torch.zeros(2, 4))
        def test_stretch_rms():
            "Bonus: also write RMSNorm(dim), as in Llama: no mean, no bias, eps=1e-6"
            x = torch.randn(3, 5, 16) * 4 + 2; close(sol.RMSNorm(16)(x), nn.RMSNorm(16, eps=1e-6)(x))
            assert len(list(sol.RMSNorm(8).parameters())) == 1
        """,
        """
        class LayerNorm(nn.Module):
            def __init__(self, dim, eps=1e-5):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))
                self.bias = nn.Parameter(torch.zeros(dim))

            def forward(self, x):
                mu = x.mean(-1, keepdim=True)
                var = x.var(-1, keepdim=True, unbiased=False)
                return self.weight * (x - mu) / (var + self.eps).sqrt() + self.bias


        class RMSNorm(nn.Module):
            def __init__(self, dim, eps=1e-6):
                super().__init__()
                self.eps = eps
                self.weight = nn.Parameter(torch.ones(dim))

            def forward(self, x):
                return self.weight * x / (x.pow(2).mean(-1, keepdim=True) + self.eps).sqrt()
        """,
        ["Which dim do you average over? `keepdim=True` saves you here.", "`x.var()` divides by N − 1 unless told otherwise. And where exactly does eps go: inside or outside the square root?"],
        forbid=["layer_norm", "rms_norm"]),
]),
quest("curves", "Read the curve", 10, [
    lab("The gap", "A network with 100 times more parameters than data points. A tenth of the labels are wrong. We watch training and validation loss.",
        "What does the **validation** loss do?", ["Falls together with the training loss", "Falls, then climbs while training loss goes to 0", "Climbs from the first step", "Stays flat"], 1,
        "First the net learns the pattern, then it memorises the wrong labels, and becomes confidently wrong. The lowest point of the validation curve is where you stop. More data, dropout or weight decay move it.",
        """
        torch.manual_seed(0)
        def data(n, noise):
            x = torch.randn(n, 2)
            y = (x[:, 0] * x[:, 1] > 0).long()
            flip = torch.rand(n) < noise
            return x, torch.where(flip, 1 - y, y)

        (x, y), (xv, yv) = data(200, 0.1), data(4000, 0.1)
        net = nn.Sequential(nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2))
        opt = torch.optim.Adam(net.parameters(), lr=2e-3)
        for step in range(2001):
            loss = F.cross_entropy(net(x), y)
            opt.zero_grad(); loss.backward(); opt.step()
            if step % 20 == 0:
                with torch.no_grad(): track(step, train=loss, val=F.cross_entropy(net(xv), yv))
        """),
    choice("Training loss and validation loss are both high and flat, side by side. What helps?", ["More regularisation", "More data", "A bigger model, or a better learning rate", "Early stopping"], 2,
        "No gap means no overfitting. The model has not even learned the training data: that is underfitting."),
]),
quest("broken", "Autopsy of a training loop", 12, [
    code("Four bugs, one loop", """
        This classifier trains without any error message, and is terrible. That is what real ML bugs look like.

        There are **four** bugs. Find them all.""",
        """
        def train(model, X, y, epochs=30, batch=32, lr=1e-2):
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            model.eval()
            for epoch in range(epochs):
                perm = torch.randperm(len(X))
                X = X[perm]
                for i in range(0, len(X), batch):
                    xb, yb = X[i:i+batch], y[i:i+batch]
                    probs = model(xb).softmax(-1)
                    loss = F.cross_entropy(probs, yb)
                    loss.backward()
                    opt.step()
            return model
        """,
        """
        def _toy():
            X = torch.randn(600, 8); y = (X[:, 0] * X[:, 1] > 0).long() + 2 * (X[:, 2] > 0).long(); return X, y
        class Rec(nn.Module):
            def __init__(s):
                super().__init__(); s.net = nn.Sequential(nn.Linear(8, 64), nn.ReLU(), nn.Linear(64, 4)); s.modes = []; s.seen = []; s.grads = []
            def forward(s, x):
                s.modes.append(s.training); s.seen.append(x.detach().clone()); g = s.net[0].weight.grad; s.grads.append(0. if g is None else g.abs().sum().item()); return s.net(x)
        def test_accuracy():
            "Above 93% accuracy"
            X, y = _toy(); m = Rec(); sol.train(m, X, y); a = (m.net(X).argmax(-1) == y).float().mean().item(); assert a > .93, f"accuracy {a:.1%}"
        def test_mode():
            "Dropout and batchnorm would behave correctly during training"
            X, y = _toy(); m = Rec(); sol.train(m, X, y, epochs=1); assert all(m.modes), "the model is not in training mode"
        def test_grads():
            "Each update uses only its own batch"
            seen = []; o = torch.optim.Adam.step
            class M(Rec): pass
            X, y = _toy(); m = M(); ref = []
            def step(s, *a, **k):
                g = m.net[2].bias.grad; seen.append(g.abs().max().item()); return o(s, *a, **k)
            torch.optim.Adam.step = step
            try: sol.train(m, X, y, epochs=6)
            finally: torch.optim.Adam.step = o
            assert max(seen) <= 1.0, "gradients pile up from step to step"
        def test_loss():
            "The loss receives what it expects"
            got = []; o = F.cross_entropy
            def spy(l, t, **k): got.append(((l.sum(-1) - 1).abs().max() < 1e-4).item()); return o(l, t, **k)
            F.cross_entropy = spy
            try: X, y = _toy(); sol.train(Rec(), X, y, epochs=1)
            finally: F.cross_entropy = o
            assert not any(got), "cross_entropy applies softmax itself"
        """,
        """
        def train(model, X, y, epochs=30, batch=32, lr=1e-2):
            opt = torch.optim.Adam(model.parameters(), lr=lr)
            model.train()                                   # 1. was eval()
            for epoch in range(epochs):
                perm = torch.randperm(len(X))
                X, y = X[perm], y[perm]                     # 2. labels were not shuffled with X
                for i in range(0, len(X), batch):
                    xb, yb = X[i:i+batch], y[i:i+batch]
                    loss = F.cross_entropy(model(xb), yb)   # 3. softmax was applied twice
                    opt.zero_grad()                         # 4. gradients were never cleared
                    loss.backward()
                    opt.step()
            return model
        """,
        ["Read each line and ask: what would I see if this were wrong?", "One bug is in the data, one in the loss, one in the gradients, one in the model state."], debug=True),
]),
quest("boss", "Boss: 500 parameters", 25, [
    code("Two spirals, tiny brain", """
        Two interleaved spirals. Write `solve(X, y)` and return a trained `nn.Module` that maps (N, 2) to (N, 2) logits.

        - at most **500 parameters**
        - at least **97 %** accuracy on unseen points
        - 45 seconds

        Architecture, init, optimiser, schedule, features: your call. Use `track()` and experiment.""",
        """
        def make_spirals(n=1000, noise=0.05):
            t = torch.rand(n) * 3 * math.pi + 0.5
            y = torch.randint(2, (n,))
            r = t / 10
            a = t + math.pi * y
            return torch.stack([r * a.cos(), r * a.sin()], 1) + noise * 0.3 * torch.randn(n, 2), y


        def solve(X, y):
            ...
            return model


        # your own test bench
        # X, y = make_spirals()
        # model = solve(X, y)
        """,
        """
        def _sp(n):
            t = torch.rand(n) * 3 * math.pi + .5; y = torch.randint(2, (n,)); r = t / 10; a = t + math.pi * y
            return torch.stack([r * a.cos(), r * a.sin()], 1) + .015 * torch.randn(n, 2), y
        def test_boss():
            "≤ 500 parameters and ≥ 97% on unseen points"
            X, y = _sp(1000); m = sol.solve(X, y); n = sum(p.numel() for p in m.parameters()); XT, yT = _sp(4000)
            dev = next(m.parameters()).device
            with torch.no_grad(): a = (m(XT.to(dev)).argmax(-1).cpu() == yT).float().mean().item()
            RESULT.update(accuracy=a, params=n)
            assert n <= 500, f"{n} parameters"
            assert a >= .97, f"accuracy {a:.1%} with {n} parameters"
            return f"{a:.1%} with {n} parameters"
        def test_stretch_tiny():
            "Bonus: same accuracy with ≤ 120 parameters"
            assert RESULT.get("params", 999) <= 120 and RESULT["accuracy"] >= .97, f"{RESULT.get('params')} parameters, accuracy {RESULT.get('accuracy', 0):.1%}"
        """,
        """
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.net = nn.Sequential(nn.Linear(3, 12), nn.Tanh(), nn.Linear(12, 4), nn.Tanh(), nn.Linear(4, 2))

            def forward(self, x):
                r = x.norm(dim=1, keepdim=True)          # rotate by the radius: the spiral unrolls
                a = 10 * r
                u = (x[:, :1] * a.cos() + x[:, 1:] * a.sin()) / (r + 1e-3)
                v = (x[:, 1:] * a.cos() - x[:, :1] * a.sin()) / (r + 1e-3)
                return self.net(torch.cat([u, v, r], 1))


        def solve(X, y):
            model = Net()
            opt = torch.optim.AdamW(model.parameters(), lr=0.02)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1000)
            for step in range(1000):
                loss = F.cross_entropy(model(X), y)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            return model
        """,
        ["Stuck around 70 %? Check capacity first: can the net overfit 50 points?", "What does a spiral look like in polar coordinates? Features inside the module cost no parameters."], timeout=60),
], boss=True),
])
