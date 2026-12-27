from ..dsl import *

world("camp", "Base camp", "Rusty in Python? Scared of formulas? Start here. Everyone else can skip it.", "Foundations", [
quest("python", "Python, reloaded", 12, [
    card("The five lines you need back", """
        You can code, so this is only about the vocabulary. ML code uses a small part of Python, over and over.""",
        """
        xs = [3, 1, 4, 1, 5]
        xs[0], xs[-1], xs[1:3]          # 3, 5, [1, 4]     end is not included
        [x * 2 for x in xs if x > 1]    # [6, 8, 10]       build a list in one line
        ages = {"ada": 36}; ages.get("bob", 0)             # 0 if missing
        for i, x in enumerate(xs): ...  # index and value
        for a, b in zip(xs, xs[1:]): ...                   # neighbours: (3,1) (1,4) ...
        """),
    choice("`xs = [10, 20, 30, 40]`. What is `xs[:-1]`?", ["`[40]`", "`[10, 20, 30]`", "`[20, 30, 40]`", "`40`"], 1,
        "Everything except the last. You will see `x[:-1]` and `x[1:]` in every language model: input and target, shifted by one."),
    code("Four finger exercises", """
        One or two lines each. The bodies are missing, the rest is there.

        - `last(xs, n)`: the last `n` items
        - `even_squares(xs)`: squares of the even numbers, in order
        - `count(words)`: dict word → how often
        - `shifted(xs)`: list of pairs (item, next item)""",
        """
        def last(xs, n):
            return ...

        def even_squares(xs):
            return [... for x in xs if ...]

        def count(words):
            counts = {}
            for w in words:
                counts[w] = ...
            return counts

        def shifted(xs):
            return list(zip(..., ...))
        """,
        """
        def test_last():
            "last"
            assert sol.last([1, 2, 3, 4], 2) == [3, 4], sol.last([1, 2, 3, 4], 2)
        def test_even():
            "even_squares"
            assert sol.even_squares([1, 2, 3, 4]) == [4, 16], sol.even_squares([1, 2, 3, 4])
        def test_count():
            "count"
            r = sol.count("a b a".split()); assert r == {"a": 2, "b": 1}, r
        def test_shifted():
            "shifted"
            r = sol.shifted([5, 6, 7]); assert r == [(5, 6), (6, 7)], r
        """,
        """
        def last(xs, n):
            return xs[-n:]

        def even_squares(xs):
            return [x * x for x in xs if x % 2 == 0]

        def count(words):
            counts = {}
            for w in words:
                counts[w] = counts.get(w, 0) + 1
            return counts

        def shifted(xs):
            return list(zip(xs, xs[1:]))
        """, ["Negative indices count from the end: `xs[-2]` is the second to last.", "`counts.get(w, 0)` gives 0 for a word you have not seen yet."], xp=30),
]),
quest("objects", "Things that remember", 12, [
    card("Why ML code is full of classes", """
        A neural network layer = numbers it remembers + a function that uses them. That is exactly a class: `__init__` stores, `forward` computes.

        `super().__init__()` means: first do the setup of the class I build on.""",
        """
        class Doubler:
            def __init__(self, start): self.value = start      # remember
            def __call__(self, x):     return x * self.value   # makes obj(x) work

        d = Doubler(2)
        d(21)    # 42
        """),
    code("A meter that remembers", """
        During training you want the average loss so far. Write `class Meter`:

        - `Meter()` starts empty
        - `meter(x)` adds a value and returns the **average of all values so far**
        - `meter.reset()` forgets everything""",
        """
        class Meter:
            def __init__(self):
                self.total = 0.0
                self.n = 0

            def __call__(self, x):
                ...

            def reset(self):
                ...
        """,
        """
        def test_mean():
            "Average so far"
            m = sol.Meter(); r = [m(2), m(4), m(9)]; assert r == [2, 3, 5], r
        def test_two():
            "Two meters do not share their memory"
            a, b = sol.Meter(), sol.Meter(); a(100); assert b(1) == 1
        def test_reset():
            "reset forgets"
            m = sol.Meter(); m(10); m.reset(); assert m(2) == 2
        """,
        """
        class Meter:
            def __init__(self):
                self.total = 0.0
                self.n = 0

            def __call__(self, x):
                self.total += x
                self.n += 1
                return self.total / self.n

            def reset(self):
                self.total = 0.0
                self.n = 0
        """, ["`self.total += x` changes what the object remembers.", "`reset` sets the same two values as `__init__`."], xp=30),
    code("Read the red text", """
        Errors are the most helpful thing Python says. Read the **last** line first: what. Then the line number: where.

        This code has three bugs. Run it, read, fix, run again. `summary(losses)` should return `(lowest, position of the lowest, last)`.""",
        """
        def summary(losses):
            best = min(loses)
            where = losses.find(best)
            return best, where, losses[len(losses)]

        print(summary([4.0, 2.5, 3.0]))
        """,
        """
        def test_fixed():
            "Returns lowest, position, last"
            r = sol.summary([4.0, 2.5, 3.0]); assert tuple(r) == (2.5, 1, 3.0), r
        """,
        """
        def summary(losses):
            best = min(losses)
            where = losses.index(best)
            return best, where, losses[-1]

        print(summary([4.0, 2.5, 3.0]))
        """, ["NameError: a name Python does not know. Usually a typo.", "Lists have no `find`. Strings do. What is it called for lists?", "Counting starts at 0, so the last index is `len − 1`, or simply −1."], debug=True, xp=30),
]),
quest("symbols", "Formulas are code in disguise", 15, [
    card("Put it in boxes", """
        Never read a formula as a whole. Four steps, every time:

        1. **Name** each symbol in plain words
        2. Write down its **shape**: one number, a list, a table?
        3. Plug in **tiny numbers**, on paper
        4. **Code** it and compare with step 3

        Try step 1 here. Tap the pieces.""",
        formula=[("ŷ", "The prediction. A hat means: guessed by the model. Shape: one number."), (" = ", None), ("Σᵢ", "Add up, for every i. In code: a for loop, or sum()."), ("wᵢ", "Weight number i: how much input i counts. The model learns it."), (" · ", None), ("xᵢ", "Input number i."), (" + ", None), ("b", "Bias: a constant offset. Also learned.")],
        code="y_hat = sum(w[i] * x[i] for i in range(len(x))) + b"),
    number("w = [2, −1], x = [3, 4], b = 1. What is ŷ?", 3, "2·3 + (−1)·4 + 1 = 3. You just computed a neuron by hand.", .001),
    code("Translate three formulas", """
        Pure Python, no torch. Σ becomes `sum(... for ...)`.

        - `neuron(w, x, b)` = Σᵢ wᵢ·xᵢ + b
        - `mean(x)` = (1/n) Σᵢ xᵢ, often written μ
        - `mse(y, t)` = (1/n) Σᵢ (yᵢ − tᵢ)², the mean squared error: how wrong are the guesses?""",
        """
        def neuron(w, x, b):
            return sum(... for wi, xi in zip(w, x)) + b

        def mean(x):
            return ...

        def mse(y, t):
            return ...
        """,
        """
        def test_neuron():
            "neuron"
            assert sol.neuron([2, -1], [3, 4], 1) == 3
        def test_mean():
            "mean"
            assert sol.mean([1, 2, 6]) == 3
        def test_mse():
            "mse"
            r = sol.mse([1, 2], [1, 5]); assert r == 4.5, f"{r}, expected (0² + 3²) / 2 = 4.5"
        """,
        """
        def neuron(w, x, b):
            return sum(wi * xi for wi, xi in zip(w, x)) + b

        def mean(x):
            return sum(x) / len(x)

        def mse(y, t):
            return sum((yi - ti) ** 2 for yi, ti in zip(y, t)) / len(y)
        """, ["What stands behind the Σ goes in front of the `for`.", "`mse` is `mean` applied to a list of squared differences."], xp=30),
    choice("A paper writes 𝔼[r] and you have a list `rewards`. What do you type?", ["`max(rewards)`", "`sum(rewards) / len(rewards)`", "`random.choice(rewards)`", "`rewards ** 2`"], 1,
        "𝔼 is the expected value: the average if you repeat it forever. With samples, you just take the mean. That covers most 𝔼 signs in ML papers."),
]),
quest("chance", "Turning scores into chances", 15, [
    card("exp and log are a pair", """
        **exp** turns any number into a positive one. **log** undoes it. Two facts carry most of ML:

        - log turns multiplying into adding: log(a·b) = log a + log b
        - log of a probability is ≤ 0. The surer, the closer to 0. So −log p measures **surprise**""",
        code="math.exp(0)     # 1.0\nmath.log(1)     # 0.0\n-math.log(0.5)  # 0.69   a coin flip\n-math.log(0.01) # 4.6    very surprised"),
    lab("Multiply until it breaks", "A sentence of 1,000 tokens, each with probability 0.1. We multiply all of them, and add all the logs.",
        "What does the product show?", ["A very small but correct number", "Exactly 0", "An error", "1"], 1,
        "10⁻¹⁰⁰⁰ does not fit in a computer number, so it becomes 0 and everything is lost. The sum of logs is a harmless −2302.6. That is why ML always works with log-probabilities.",
        """
        product, logs = 1.0, 0.0
        for i in range(1000):
            product *= 0.1
            logs += math.log(0.1)
            if i in (9, 99, 299, 399, 999):
                print(f"{i + 1:4d} tokens   product {product:.3g}   sum of logs {logs:.1f}")
        """),
    code("Softmax by hand", """
        A model outputs scores (called **logits**). Softmax turns them into probabilities. Pure Python:

        - `softmax(z)`: pᵢ = exp(zᵢ) / Σⱼ exp(zⱼ)
        - `surprise(z, target)`: −log of the probability of entry `target`""",
        """
        def softmax(z):
            powers = [... for v in z]
            total = ...
            return [... for p in powers]

        def surprise(z, target):
            return ...
        """,
        """
        def test_softmax():
            "Positive, sums to 1, right values"
            p = sol.softmax([1., 2., 3.]); assert abs(sum(p) - 1) < 1e-9, f"sum {sum(p)}"; assert all(abs(a - b) < 1e-4 for a, b in zip(p, [.0900, .2447, .6652])), p
        def test_same():
            "Equal scores give equal chances"
            assert all(abs(v - .25) < 1e-9 for v in sol.softmax([7., 7., 7., 7.]))
        def test_surprise():
            "surprise"
            assert abs(sol.surprise([1., 2., 3.], 2) - .4076) < 1e-3 and sol.surprise([1., 2., 3.], 0) > 2
        """,
        """
        def softmax(z):
            powers = [math.exp(v) for v in z]
            total = sum(powers)
            return [p / total for p in powers]

        def surprise(z, target):
            return -math.log(softmax(z)[target])
        """, ["i is *this* entry, j runs over *all* entries. So the bottom part is one single number.", "`surprise` can call your `softmax`. This is the loss every LLM is trained on."], xp=30),
]),
quest("tables", "Arrows and tables", 15, [
    card("One operation runs all of AI", """
        A **vector** is a list of numbers. The **dot product** multiplies pairwise and adds up. Big = the two point the same way.

        A **matrix** is a table. Matrix times matrix = every row of the first dotted with every column of the second. Rule: the inner sizes must match and vanish.""",
        code="[1, 2] · [3, 4]  =  1·3 + 2·4  =  11\n\n(2, 3) @ (3, 5)  →  (2, 5)"),
    choice("`A` has shape (32, 10), `B` has shape (10, 4). What is the shape of `A @ B`?", ["(10, 10)", "(32, 4)", "(4, 32)", "Error"], 1,
        "The inner 10s meet and vanish. Read it as: 32 examples with 10 features each become 32 examples with 4 features. That is a layer."),
    code("Build matmul", """
        Write `matmul(A, B)` for lists of lists, with plain loops.

        `C[i][j]` = Σₖ `A[i][k]` · `B[k][j]`

        If the inner sizes do not match, raise a `ValueError`.""",
        """
        def matmul(A, B):
            n, inner, m = len(A), len(B), len(B[0])
            if len(A[0]) != inner:
                raise ValueError(f"inner sizes differ: {len(A[0])} and {inner}")
            C = [[0.0] * m for _ in range(n)]
            for i in range(n):
                for j in range(m):
                    ...
            return C
        """,
        """
        def test_small():
            "A case you can check by hand"
            r = sol.matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]); assert r == [[19, 22], [43, 50]], r
        def test_torch():
            "Agrees with PyTorch on a (3, 4) @ (4, 2)"
            a, b = torch.randn(3, 4), torch.randn(4, 2); close(torch.tensor(sol.matmul(a.tolist(), b.tolist())), a @ b, tol=1e-4)
        """,
        """
        def matmul(A, B):
            n, inner, m = len(A), len(B), len(B[0])
            if len(A[0]) != inner:
                raise ValueError(f"inner sizes differ: {len(A[0])} and {inner}")
            C = [[0.0] * m for _ in range(n)]
            for i in range(n):
                for j in range(m):
                    C[i][j] = sum(A[i][k] * B[k][j] for k in range(inner))
            return C
        """, ["i and j are fixed inside the loops. Only k still runs.", "It is one dot product: row i of A with column j of B."], xp=30),
]),
quest("slope", "Which way is down?", 18, [
    card("A derivative is a nudge", """
        Nudge the input a tiny bit. How much does the output move? That ratio is the **derivative**, the slope. ∂ is the same thing when there are several inputs and you nudge only one.

        **Gradient** = the list of all these slopes. It points uphill. Learning = take a small step the other way.""",
        formula=[("dL/dw", "How strongly the loss L reacts to a change of w. One number."), (" ≈ ", None), ("( L(w + h)", "The loss after nudging w up by a little h."), (" − ", None), ("L(w − h) )", "The loss after nudging w down."), (" / ", None), ("2h", "The distance between the two nudges.")]),
    number("L(w) = w². At w = 3, what is the slope? (Try the nudge with h = 0.01 if you forgot the rule.)", 6, "(3.01² − 2.99²) / 0.02 = 6. The rule is 2w. You never need more than the nudge to check a derivative.", .01),
    code("Learn by walking downhill", """
        Write two functions:

        - `slope(f, x, h=1e-4)`: the nudge formula
        - `descend(f, x, lr, steps)`: repeat `x ← x − lr · slope(f, x)`, return the final x

        That is all of deep learning in one line. The rest is speed.""",
        """
        def slope(f, x, h=1e-4):
            return ...

        def descend(f, x, lr, steps):
            for _ in range(steps):
                ...
            return x

        print(descend(lambda x: (x - 5) ** 2, 0.0, 0.1, 100))
        """,
        """
        def test_slope():
            "The slope is right"
            assert abs(sol.slope(lambda x: x ** 2, 3.) - 6) < 1e-3 and abs(sol.slope(math.sin, 0.) - 1) < 1e-3
        def test_descend():
            "Finds the bottom of a valley"
            r = sol.descend(lambda x: (x - 5) ** 2, 0., .1, 100); assert abs(r - 5) < 1e-3, f"ended at {r}, the bottom is at 5"
        def test_one():
            "One step has the right size and direction"
            r = sol.descend(lambda x: x ** 2, 1., .1, 1); assert abs(r - .8) < 1e-4, f"{r}, expected 1 − 0.1·2 = 0.8"
        """,
        """
        def slope(f, x, h=1e-4):
            return (f(x + h) - f(x - h)) / (2 * h)

        def descend(f, x, lr, steps):
            for _ in range(steps):
                x = x - lr * slope(f, x)
            return x

        print(descend(lambda x: (x - 5) ** 2, 0.0, 0.1, 100))
        """, ["Type the formula from the card, piece by piece. Mind the brackets around 2h.", "`f` is a function you received as an argument. Call it: `f(x + h)`."], xp=30),
    number("Chain rule: w changes z with slope 3, and z changes L with slope 2. How strongly does w change L?", 6, "Slopes along a chain multiply: 2 · 3 = 6. **Backpropagation** is this, done backwards through millions of steps.", .001),
]),
quest("torch", "First contact with PyTorch", 18, [
    card("A tensor is a table that can do things", """
        PyTorch = lists of numbers that run on the GPU + automatic slopes. When you are lost, print the **shape**. Always the shape.""",
        """
        x = torch.tensor([[1., 2., 3.],
                          [4., 5., 6.]])
        x.shape          # (2, 3): 2 rows, 3 columns
        x[0]             # first row: 1, 2, 3
        x[:, 1]          # second column: 2, 5
        x.sum(0)         # dim 0 vanishes → (3,)
        x.mean(1)        # dim 1 vanishes → (2,)
        x > 2            # table of True/False
        x[x > 2]         # only those values: 3, 4, 5, 6
        """),
    choice("`x` has shape (8, 100): 8 students, 100 answers each. How do you get **one average per student**?", ["`x.mean(0)`", "`x.mean(1)`", "`x.mean()`", "`x[1].mean()`"], 1,
        "The dim you name is the one that disappears. You want 8 numbers, so the 100 must go: dim 1."),
    code("Six one-liners", """
        `x` is a float tensor (N, D). No loops.

        - `first_column(x)`: (N,)
        - `row_sums(x)`: (N,)
        - `center(x)`: subtract from each column its own mean, (N, D)
        - `count_positive(x)`: how many entries are > 0, as a Python int
        - `biggest_per_row(x)`: the **position** of the largest entry per row, (N,)
        - `flatten(x)`: one long vector (N·D,)""",
        """
        def first_column(x):    return ...
        def row_sums(x):        return ...
        def center(x):          return ...
        def count_positive(x):  return ...
        def biggest_per_row(x): return ...
        def flatten(x):         return ...
        """,
        """
        X = torch.tensor([[1., -2., 3.], [4., 5., -6.]])
        def test_a():
            "first_column"
            close(sol.first_column(X), [1., 4.])
        def test_b():
            "row_sums"
            close(sol.row_sums(X), [2., 3.])
        def test_c():
            "center"
            close(sol.center(X), [[-1.5, -3.5, 4.5], [1.5, 3.5, -4.5]])
        def test_d():
            "count_positive"
            r = sol.count_positive(X); assert r == 4 and isinstance(r, int), f"{r!r}. A tensor with one number becomes a Python number with .item()"
        def test_e():
            "biggest_per_row"
            assert sol.biggest_per_row(X).tolist() == [2, 1]
        def test_f():
            "flatten"
            assert sol.flatten(X).tolist() == [1, -2, 3, 4, 5, -6]
        """,
        """
        def first_column(x):    return x[:, 0]
        def row_sums(x):        return x.sum(1)
        def center(x):          return x - x.mean(0)
        def count_positive(x):  return (x > 0).sum().item()
        def biggest_per_row(x): return x.argmax(1)
        def flatten(x):         return x.reshape(-1)
        """, ["`:` means everything along this dim.", "Summing a True/False table counts the Trues.", "The position of a maximum is called `argmax`. `reshape(-1)`: −1 means work it out yourself."], xp=30),
    lab("Slopes for free", "You computed slopes by nudging. PyTorch records what you do and gets them exactly, all at once.",
        "L = (w·x − 10)² with w = 2, x = 3. Which sign does the slope dL/dw have?", ["Positive: more w, more loss", "Negative: more w, less loss", "Zero"], 1,
        "w·x is 6, the goal is 10, so w should grow. The slope is 2 · (6 − 10) · 3 = −24. Stepping *against* it raises w. The nudge agrees.",
        """
        w = torch.tensor(2.0, requires_grad=True)      # please record what happens to w
        x = 3.0
        L = (w * x - 10) ** 2
        L.backward()                                   # walk back, fill in the slopes
        print("PyTorch says", w.grad.item())

        f = lambda w: (w * x - 10) ** 2
        print("the nudge says", (f(2.001) - f(1.999)) / 0.002)
        """),
]),
quest("train", "The loop you write 1,000 times", 18, [
    card("Five lines, always the same", """
        Guess, measure, clear old slopes, compute slopes, step. Every model on Earth is trained by this loop, from your laptop to a GPU cluster.""",
        """
        for step in range(1000):
            guess = model(x)             # 1 forward
            loss = F.mse_loss(guess, y)  # 2 how wrong?
            opt.zero_grad()              # 3 forget old slopes
            loss.backward()              # 4 new slopes
            opt.step()                   # 5 small step downhill
        """),
    choice("You forget `opt.zero_grad()`. What happens?", ["An error", "Old and new slopes add up, and the steps go wrong", "Nothing", "Training is just slower"], 1,
        "PyTorch **adds** to `.grad`, on purpose. No error message, only a strangely wobbly loss. Silent bugs like this are why you look at curves."),
    code("Your first layer, your first loop", """
        Fill the gaps.

        - `class Line(nn.Module)`: learns `w` and `b`, computes w·x + b. `nn.Parameter` marks a tensor as learnable
        - `train(model, x, y, lr=0.1, steps=300)`: the loop with `F.mse_loss` and `torch.optim.SGD`. Return the final loss as a Python number

        The data follows y = 3x − 1 plus noise. Will your line find that?""",
        """
        class Line(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))
                self.b = ...

            def forward(self, x):
                return ...

        def train(model, x, y, lr=0.1, steps=300):
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            for step in range(steps):
                ...
            return loss.item()

        x = torch.randn(200)
        y = 3 * x - 1 + 0.1 * torch.randn(200)
        line = Line()
        print("loss", train(line, x, y), " w", line.w.item(), " b", line.b.item())
        """,
        """
        def test_params():
            "PyTorch knows both parameters"
            n = {k for k, _ in sol.Line().named_parameters()}; assert n == {"w", "b"}, f"it knows only {n or 'nothing'}. Did you wrap b in nn.Parameter?"
        def test_learn():
            "Finds slope and offset"
            x = torch.randn(200); m = sol.Line(); l = sol.train(m, x, -2 * x + 4 + .1 * torch.randn(200)); assert abs(m.w.item() + 2) < .05 and abs(m.b.item() - 4) < .05, f"w {m.w.item():.2f}, b {m.b.item():.2f}, expected −2 and 4"; assert isinstance(l, float) and l < .05
        """,
        """
        class Line(nn.Module):
            def __init__(self):
                super().__init__()
                self.w = nn.Parameter(torch.zeros(1))
                self.b = nn.Parameter(torch.zeros(1))

            def forward(self, x):
                return self.w * x + self.b

        def train(model, x, y, lr=0.1, steps=300):
            opt = torch.optim.SGD(model.parameters(), lr=lr)
            for step in range(steps):
                loss = F.mse_loss(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
            return loss.item()

        x = torch.randn(200)
        y = 3 * x - 1 + 0.1 * torch.randn(200)
        line = Line()
        print("loss", train(line, x, y), " w", line.w.item(), " b", line.b.item())
        """, ["The five lines on the card fit in here almost word for word.", "You never call `forward` yourself. `model(x)` does it."], xp=30),
]),
quest("boss", "Boss: First brain", 30, [
    code("Learn a circle", """
        Points in a square. Class 1 lies inside a circle, class 0 outside. No straight line can separate them, so you need a hidden layer.

        Write `solve(x, y)`: train a small network on `x` (N, 2) and `y` (N,) with values 0 or 1. Return a model with `model(x)` → (N, 2) scores.

        - at least **96 %** correct on new points, 20 seconds
        - building blocks: `nn.Sequential`, `nn.Linear(in, out)`, `nn.ReLU()`, `F.cross_entropy(scores, y)`, `torch.optim.Adam`

        Nothing here is new. You only put the boxes together.""",
        """
        def solve(x, y):
            model = nn.Sequential(...)
            ...
            return model
        """,
        """
        def _d(n): x = torch.rand(n, 2) * 4 - 2; return x, (x.pow(2).sum(1) < 2).long()
        def test_boss():
            "At least 96 % on points it has never seen"
            import time; x, y = _d(1000); t = time.time(); m = sol.solve(x, y); s = time.time() - t; a, b = _d(4000)
            with torch.no_grad(): o = m(a)
            assert o.shape == (4000, 2), f"scores have shape {tuple(o.shape)}, expected (4000, 2)"; r = (o.argmax(1) == b).float().mean().item(); assert r >= .96 and s < 25, f"{r:.1%} correct in {s:.0f} s"; return f"{r:.1%} correct"
        """,
        """
        def solve(x, y):
            model = nn.Sequential(nn.Linear(2, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 2))
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            for step in range(500):
                loss = F.cross_entropy(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if step % 10 == 0:
                    track(step, loss=loss)
            return model
        """, ["2 numbers go in, 2 scores come out. In between: something wider, with a ReLU.", "The loop is the one from the last quest, with another loss and `torch.optim.Adam(..., lr=0.01)`.", "Stuck at about 60 %? Then the ReLU is missing. Without it, two layers are still one straight line."]),
], boss=True),
])
WORLDS[-1]["optional"] = True
