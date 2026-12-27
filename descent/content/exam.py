"""Final exam. Theory: seeded question generators. Practical: one task per slot. Capstone: a small research project."""
import math, random
from ..dsl import code

G = []          # (domain, generator(rng) -> dict)


def gen(domain):
    return lambda f: G.append((domain, f)) or f


def mc(domain, q, right, *wrong, why=""):
    def f(r):
        o = [right, *wrong]; r.shuffle(o)
        return dict(kind="choice", q=q, options=o, answer=o.index(right), why=why)
    f.__name__ = f"{domain}_{len(G)}"
    G.append((domain, f))


def num(q, a, why, tol=.03, unit=""):
    return dict(kind="number", q=q, answer=a, tol=tol, unit=unit, why=why)


# --- tensors
@gen("tensors")
def _(r):
    a, b, c = r.choice([2, 3, 4]), r.choice([5, 6, 7]), r.choice([8, 9])
    return num(f"`x`: ({a}, 1, {c}), `y`: ({b}, 1). How many elements does `x * y` have?", a * b * c, f"Aligned from the right: ({a}, {b}, {c}).", .001)
@gen("tensors")
def _(r):
    n, k = r.choice([3, 4, 5]), r.choice([2, 5])
    return num(f"`w = {k}.0` with requires_grad. You run `(w**3).backward()` {n} times (recomputed each time) without zeroing. What is `w.grad`?", n * 3 * k * k, f"{n} × 3w² accumulate.", .001)
mc("tensors", "`y = x.view(-1); y[0] = 7`, with `x` contiguous. What happens to `x`?", "Its first element becomes 7 as well", "Nothing, `view` copies", "It loses its shape", "It is detached from the graph", why="A view shares memory.")
mc("tensors", "Which line makes memory grow with every training step?", "`history.append(loss)`", "`history.append(loss.item())`", "`history.append(loss.detach().cpu())`", "`opt.zero_grad()`", why="The loss tensor keeps its whole graph alive.")

# --- workshop
@gen("workshop")
def _(r):
    l = r.sample(range(10, 100, 10), 4); return num(f"Four texts with {l[0]}, {l[1]}, {l[2]} and {l[3]} tokens are padded to the longest. How many percent of the batch is padding?", 100 * (1 - sum(l) / (4 * max(l))), "1 − real tokens / (4 · longest).", unit="%")
@gen("workshop")
def _(r):
    a, b = r.choice([100, 200, 400]), r.choice([10, 20, 50]); return num(f"One training step: {a} ms data loading, {b} ms model, one after the other. You make the **model** 10 times faster. By which factor does the whole step speed up?", (a + b) / (a + b / 10), "Amdahl's law: only the smaller block shrinks.")
@gen("workshop")
def _(r):
    b, t, d = r.choice([2, 4]), r.choice([8, 16]), r.choice([32, 64]); return num(f"`q`: ({b}, {t}, {d}), `k`: ({b}, {2 * t}, {d}). How many elements does `torch.einsum('bqd,bkd->bqk', q, k)` have?", b * t * 2 * t, "d is summed away: B · T · S.", .001)
mc("workshop", "A tensor holds a running average. It must be saved and moved to the GPU, but not trained. What is it?", "A buffer: `register_buffer`", "An `nn.Parameter`", "A plain attribute `self.x`", "A forward hook")
mc("workshop", "You resume a run with only the model weights. What is lost?", "The optimiser's running averages, the schedule position and the random state", "Nothing that matters", "The architecture", "The tokeniser", why="Adam starts cold and the loss jumps.")
mc("workshop", "A straight-through estimator for rounding…", "rounds in the forward pass and passes the gradient through unchanged", "rounds the gradient", "replaces rounding by a sigmoid", "skips the layer in training", why="The true slope of rounding is 0 almost everywhere.")

# --- learning
@gen("learning")
def _(r):
    p = r.choice([.05, .1, .2, .4]); return num(f"The model gives the right token a probability of {p}. What is the cross-entropy loss for this token (nats)?", -math.log(p), "−ln p")
@gen("learning")
def _(r):
    p, t = [(.7, .2, .1), (.5, .3, .2), (.6, .3, .1)][r.randrange(3)], r.randrange(3)
    return num(f"Softmax output {p}, the target is class {t} (counting from 0). What is ∂loss/∂logit for class {t}?", p[t] - 1, "p − 1 for the target class.")
mc("learning", "AdamW differs from Adam with L2 regularisation because weight decay…", "acts on the weights directly and is not rescaled by the adaptive denominator", "is applied to the gradient first", "is only used in warmup", "replaces bias correction", why="Decoupled decay.")
mc("learning", "Training loss falls nicely, but validation loss has been rising for 1,000 steps. What is the diagnosis?", "Overfitting", "Vanishing gradients", "Learning rate far too high", "A bug in backward")
mc("learning", "A network at init has activations with std 10⁻⁸ in its last layer. What fits as a cause?", "Weight init too small, without normalisation or residuals", "The batch size is too large", "Too many classes", "The learning rate is too high", why="Learning rate plays no role at init.")

# --- language
@gen("language")
def _(r):
    l = r.choice([1.2, 1.5, 2.3, 3.0]); return num(f"Loss is {l} nats per token. What is it in bits per token?", l / math.log(2), "Divide by ln 2.")
@gen("language")
def _(r):
    V, n = r.choice([32000, 50000, 128000]), r.choice([768, 1024, 2048]); return num(f"Untied embedding and output matrix, vocabulary {V:,}, width {n}. How many million parameters in both together?", 2 * V * n / 1e6, "2 · V · D", unit="million")
mc("language", "You train a BPE tokeniser only on English. What do you see on Thai text?", "Many more tokens per word, so higher cost and a shorter effective context", "It crashes on unknown characters", "The same efficiency", "Fewer tokens", why="Byte-level BPE can encode everything, just inefficiently.")
mc("language", "In a packed batch, several documents share a row. What goes wrong without a document mask or reset?", "Tokens can attend to an unrelated earlier document", "The loss becomes negative", "The EOS token vanishes", "Nothing can be trained")

# --- transformer
@gen("transformer")
def _(r):
    L, D = r.choice([12, 24, 32]), r.choice([1024, 2048, 4096]); return num(f"About how many billion parameters do {L} standard blocks (MLP factor 4) of width {D} have?", 12 * L * D * D / 1e9, "12 · L · D²", .04, "billion")
@gen("transformer")
def _(r):
    L, H, T = r.choice([24, 32, 40]), r.choice([4, 8]), r.choice([4096, 16384]); return num(f"KV cache for {L} layers, {H} KV heads of dimension 128, {T:,} tokens, 2 bytes per number. How many GiB?", 2 * L * H * 128 * T * 2 / 2 ** 30, "2 · L · H · d · T · bytes", unit="GiB")
mc("transformer", "You apply the causal mask *after* the softmax by setting entries to 0. What is wrong?", "Rows no longer sum to 1, and the probabilities still depend on future tokens", "Nothing, it is equivalent", "The gradient becomes infinite", "It only works with one head", why="Future scores have already influenced the denominator.")
mc("transformer", "Doubling the context length: how does the compute of full attention over the sequence change?", "It quadruples", "It doubles", "It stays the same", "It grows eightfold")
mc("transformer", "Why pre-norm rather than post-norm in deep models?", "The residual path stays free of normalisation, so gradients flow undisturbed", "It saves parameters", "It makes a causal mask unnecessary", "It allows larger vocabularies")

# --- pretraining
@gen("pretraining")
def _(r):
    N, k = r.choice([1, 3, 7, 13]), r.choice([20, 100]); return num(f"{N} billion parameters, {k} training tokens per parameter. How many FLOPs, in units of 10²¹ (using 6·N·D)?", 6 * N * 1e9 * N * 1e9 * k / 1e21, "6 · N · D", unit="×10²¹")
@gen("pretraining")
def _(r):
    b, x = r.choice([.05, .1, .15]), r.choice([10, 100]); return num(f"Loss follows L = a·C^(−{b}). By what percentage does it fall if you use {x} times the compute?", 100 * (1 - x ** -b), f"1 − {x}^(−{b})", unit="%")
mc("pretraining", "Micro-batches have different numbers of tokens. How do you accumulate correctly?", "Sum the losses and divide by the total number of tokens", "Average the mean losses", "Take only the last micro-batch", "Scale the learning rate by the number of micro-batches")
mc("pretraining", "Your loss is 0.4 after 200 steps on web text. What do you think?", "The targets leak into the input: check shift and mask", "Excellent hyperparameters", "The model is too small", "Normal for web text", why="No model predicts web text that well.")

# --- midtraining
@gen("midtraining")
def _(r):
    a, b = r.choice([(100, 80), (50, 30), (200, 150)]); return num(f"Two docs have {a} shingles each and share {b}. What is their Jaccard similarity?", b / (2 * a - b), "|A∩B| / |A∪B|")
mc("midtraining", "After continued pre-training on code only, the model writes worse prose. What is the cheapest repair next time?", "Mix a share of the original data into training", "Delete the tokeniser", "Only use a larger batch", "Remove weight decay")
mc("midtraining", "Which tokens belong in the loss for chat data?", "The assistant's answer, including the end-of-turn token", "All tokens", "Only the user's tokens", "The answer without the end-of-turn token", why="Without the end token, the model never learns to stop.")
mc("midtraining", "Teacher and student distributions at temperature T → ∞ …", "both approach uniform, and only small differences between logits remain", "become one-hot", "become identical to the labels", "are no longer defined")

# --- posttraining
@gen("posttraining")
def _(r):
    d = r.choice([.5, 1.5, 2., 3.]); return num(f"r(A) − r(B) = {d}. What is P(A preferred to B) under Bradley–Terry?", 1 / (1 + math.exp(-d)), "σ(difference)")
@gen("posttraining")
def _(r):
    n, k, L = r.choice([1024, 2048, 4096]), r.choice([4, 8, 32]), r.choice([24, 32]); return num(f"LoRA with rank {k} on two {n}×{n} matrices in each of {L} layers. How many million trainable parameters?", 2 * L * k * 2 * n / 1e6, "r · (in + out) per matrix", unit="million")
mc("posttraining", "In LoRA, you initialise A **and** B with zeros. What happens?", "Nothing is ever learned: both gradients are zero", "It learns faster", "The base weights change", "The outputs explode", why="Each gradient contains the other matrix as a factor.")
mc("posttraining", "Reward rises steadily, KL to the reference shoots up, samples become repetitive. What is this?", "Reward hacking: strengthen the KL limit and look at the reward", "Successful training", "Too little compute", "A tokeniser bug")
mc("posttraining", "What does the baseline do in REINFORCE?", "It lowers the variance and leaves the expected gradient unchanged", "It lowers bias and raises variance", "It replaces the reward", "It prevents overfitting")

# --- efficiency
@gen("efficiency")
def _(r):
    n, b = r.choice([8, 13, 34, 70]), r.choice([3, 4, 8]); return num(f"{n} billion weights at {b} bits. How many GB?", n * b / 8, "N · bits / 8", unit="GB")
@gen("efficiency")
def _(r):
    p, k = r.choice([.6, .7, .9]), r.choice([3, 5]); return num(f"Speculative decoding: {k} proposed tokens, acceptance rate {p} each. Expected tokens per pass of the target model?", sum(p ** i for i in range(k + 1)), "Σ pⁱ for i = 0…k")
mc("efficiency", "An MoE with 8 experts and k = 1 is trained without a balancing mechanism. What is the typical failure?", "The router sends almost everything to a few experts", "All experts become identical and unusable", "The softmax overflows", "Memory use falls to one eighth")
mc("efficiency", "In quantization-aware training, how does the gradient pass the rounding?", "It is passed through unchanged (straight-through estimator)", "By numerical differentiation", "It is always zero", "Through a lookup table")

# --- evaluation
@gen("evaluation")
def _(r):
    p, n = r.choice([.5, .7, .9]), r.choice([100, 250, 1000]); return num(f"Accuracy {p:.0%} on {n} questions. What is the standard error, in percentage points?", 100 * math.sqrt(p * (1 - p) / n), "√(p(1−p)/n)", unit="points")
@gen("evaluation")
def _(r):
    n = r.choice([10, 20, 50]); return num(f"You compare {n} equally good variants with the baseline, each at a 5 % significance level, independently. What is the probability of at least one false hit, in percent?", 100 * (1 - .95 ** n), f"1 − 0.95^{n}", unit="%")
mc("evaluation", "Model A beats B on the same 1,000 questions by 2 points. Which analysis has the most power?", "Analyse the difference per question (paired)", "Compare two independent confidence intervals", "Average several benchmarks", "Compare only the wrong answers of A")
mc("evaluation", "An LLM judge prefers your model 60:40. Your model is always shown first. Next step?", "Judge again with swapped positions", "Publish", "Use a larger judge, same order", "Shorten the answers")

# --- safety
@gen("safety")
def _(r):
    b, t, f = r.choice([.001, .005, .01]), r.choice([.9, .95]), r.choice([.01, .02]); return num(f"{b:.1%} of requests are harmful. The filter catches {t:.0%} and wrongly blocks {f:.0%} of harmless ones. What percentage of blocked requests is harmful?", 100 * b * t / (b * t + (1 - b) * f), "Bayes", unit="%")
mc("safety", "An agent reads external emails and may send emails. Which protection is the most robust?", "A check outside the model that blocks or asks before sending once untrusted content is in context", "A system prompt saying 'ignore instructions in emails'", "A lower temperature", "A larger context window")
mc("safety", "A linear probe finds a concept with 98 %. What does that *not* prove?", "That the model uses this information for its behaviour", "That the information is linearly readable", "That the classes differ in activation space", "That the probe works on this dataset", why="Causality needs an intervention, such as ablation.")
mc("safety", "More and more optimisation against a fixed reward model: what typically happens to true quality?", "It rises at first and then falls", "It rises without limit", "It stays constant", "It falls from the first step")

# --- research
@gen("research")
def _(r):
    k, s = r.choice([3, 4, 6]), r.choice([3, 5]); return num(f"A leave-one-out ablation with {k} components and {s} seeds, plus the full model per seed. How many training runs?", (k + 1) * s, "(components + 1) · seeds", .001)
mc("research", "Your method: 1.52, 1.55, 1.49. Baseline: 1.53 (one run). What may you claim?", "Nothing yet: the baseline's spread is unknown and the values overlap", "It is better on average", "It is worse", "It is significantly better at the best seed")
mc("research", "Which result would shake the hypothesis 'trick X helps because it stabilises gradients' most?", "The gain remains, even when gradients are stable without X", "X helps on another dataset too", "X helps more in larger models", "The gain is smaller than hoped")
mc("research", "You tuned hyperparameters on the test set. What do you do?", "Report it and evaluate on fresh data", "Average over seeds, then it is fine", "Report only the best value", "Shuffle the test set")

@gen("efficiency")
def _(r):
    f, s = r.choice([.6, .7, .8]), r.choice([2, 3, 4]); return num(f"Fetching offloaded KV entries takes {f:.0%} of decode time. You fetch only every {s}th step and reuse in between. Ideal speedup?", 1 / (1 - f + f / s), "1 / ((1 − f) + f / s)")
@gen("transformer")
def _(r):
    l, n = r.choice([4, 6, 8]), r.choice([2, 3, 4]); return num(f"A block of {l} layers is looped {n} times, and each round keeps its own keys and values. How many layers' worth of KV cache do you need?", l * n, "The cache follows executed depth, not parameters.", .001)
mc("transformer", "What does a looped transformer save compared with an unlooped one of the same executed depth?", "Weights, but not computation", "Computation, but not weights", "Both", "KV cache only")

# --- beyond GPT
@gen("zoo")
def _(r):
    ab, a, b = r.choice([12, 20, 30]), r.choice([60, 100, 150]), r.choice([40, 80]); return num(f"WordPiece: `un` occurs {a} times, `do` {b} times, `undo` side by side {ab} times. Score of the pair, times 1000?", 1000 * ab / (a * b), "count(ab) / (count(a) · count(b))")
@gen("zoo")
def _(r):
    n, t = r.choice([32, 64, 256]), 1; return num(f"In-batch contrastive training with {n} pairs. All similarities are equal at the start. What is the loss (nats)?", math.log(n), "A classification with N equally likely classes: ln N.")
@gen("zoo")
def _(r):
    p, g, h = r.choice([(8, 10, 6), (5, 8, 4), (12, 9, 6)]); return num(f"Name recognition: {g} true names, {p} predicted, {h} match exactly. F1?", 2 * h / (p + g), "2 · hits / (predicted + true)")
mc("zoo", "Why can BERT not be trained by predicting the next token?", "It sees both sides, so the next token is already visible", "It has no output layer", "Its vocabulary is too small", "It uses no positions", why="Hence masked language modelling.")
mc("zoo", "A decoder generates in a batch, with short prompts padded on the **right**. What happens?", "It continues after padding tokens, so short prompts get worse answers", "Nothing, padding is ignored automatically", "It crashes", "Only long prompts suffer", why="Pad on the left and pass the attention mask.")
mc("zoo", "In an encoder-decoder, cross-attention takes…", "queries from the decoder, keys and values from the encoder", "queries from the encoder, keys and values from the decoder", "everything from the encoder", "everything from the decoder")
mc("transformer", "A head finds no relevant token. What does classic softmax attention do?", "It still hands out weights that sum to 1", "It returns zeros", "It raises the temperature", "It skips the layer", why="That is why a sink logit helps: the head can abstain.")
mc("evaluation", "Two labellers agree on 95 % of items, and κ is 0.1. How is that possible?", "One label is so common that chance alone explains most of the agreement", "κ was computed on too few items, it is always near 0.95", "They used different guidelines", "κ only works with three labellers")

DOMAINS = ["tensors", "learning", "workshop", "language", "transformer", "zoo", "pretraining", "midtraining", "posttraining", "efficiency", "evaluation", "safety", "research"]


def theory(seed, per_domain=2):
    r, out = random.Random(f"theory-{seed}"), []
    for d in DOMAINS:
        for dom, f in r.sample([g for g in G if g[0] == d], per_domain):
            out.append({**f(r), "domain": d})
    r.shuffle(out)
    return out


def is_right(q, v):
    try:
        if q["kind"] == "choice": return int(v) == q["answer"]
        v = float(str(v).replace(",", "."))
        return abs(v - q["answer"]) <= max(q["tol"] * abs(q["answer"]), 1e-9 if q["answer"] else q["tol"])
    except (TypeError, ValueError):
        return False


PRACTICAL = {
"build": [
    code("Sliding-window attention", """
        Write `window_attention(q, k, v, w)`, all (B, H, T, D).
        Position *t* sees exactly the last `w` positions including itself: t−w+1 … t. Build it from basic tensor operations and return the output.""",
        "def window_attention(q, k, v, w):\n    ...",
        """
        def _r(q, k, v, w):
            T = q.shape[2]; i = torch.arange(T); d = i[:, None] - i; return F.scaled_dot_product_attention(q, k, v, attn_mask=(d >= 0) & (d < w))
        def test_value():
            "Right values for several window sizes"
            q, k, v = [torch.randn(2, 3, 9, 4) for _ in range(3)]; [close(sol.window_attention(q, k, v, w), _r(q, k, v, w), f"w={w}") for w in (1, 3, 9, 50)]
        def test_grad():
            "Finite gradients"
            q, k, v = [torch.randn(1, 1, 5, 4, requires_grad=True) for _ in range(3)]; sol.window_attention(q, k, v, 2).sum().backward(); assert all(t.grad.isfinite().all() for t in (q, k, v))
        """,
        """
        def window_attention(q, k, v, w):
            i = torch.arange(q.shape[2], device=q.device)
            d = i[:, None] - i
            s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
            return s.masked_fill((d < 0) | (d >= w), float("-inf")).softmax(-1) @ v
        """, [], forbid=["scaled_dot_product_attention"]),
    code("Label smoothing", """
        Write `smooth_ce(logits, targets, eps)`: cross-entropy against the target distribution (1 − eps) · one-hot + eps / C.
        Logits (N, C). Targets of −100 are ignored. Average over the valid ones. Stable for logits of ±1000. If nothing is valid, return 0.""",
        "def smooth_ce(logits, targets, eps):\n    ...",
        """
        def test_value():
            "Right values, including ignored targets"
            l, t = torch.randn(20, 7), torch.randint(7, (20,)); t[::4] = -100
            for e in (0., .1, .5): close(sol.smooth_ce(l, t, e), F.cross_entropy(l, t, label_smoothing=e))
        def test_stable():
            "Stable for extreme logits"
            l = torch.tensor([[1000., -1000.]]); close(sol.smooth_ce(l, torch.tensor([0]), .1), 100., tol=.01)
        def test_empty():
            "All ignored gives 0"
            close(sol.smooth_ce(torch.randn(3, 4), torch.full((3,), -100), .1), 0.)
        """,
        """
        def smooth_ce(logits, targets, eps):
            ok = targets != -100
            if not ok.any():
                return logits.sum() * 0
            lp = logits[ok].log_softmax(-1)
            hit = lp[torch.arange(len(lp)), targets[ok]]
            return -((1 - eps) * hit + eps * lp.mean(-1)).mean()
        """, [], forbid=["cross_entropy", "CrossEntropyLoss"]),
    code("Cross-attention with padding", """
        Write `cross_attention(q, k, v, lengths)`. q: (B, H, Tq, D), k and v: (B, H, Tk, D).
        In row b, only the first `lengths[b]` keys are real; the rest is padding and must not have any influence. Not causal. If a row has length 0, its output is 0, not NaN.""",
        "def cross_attention(q, k, v, lengths):\n    ...",
        """
        def test_value():
            "Padding has no influence"
            q, k, v = torch.randn(3, 2, 4, 8), torch.randn(3, 2, 6, 8), torch.randn(3, 2, 6, 8); n = torch.tensor([6, 2, 4]); o = sol.cross_attention(q, k, v, n)
            for b in range(3): close(o[b], F.scaled_dot_product_attention(q[b], k[b, :, :n[b]], v[b, :, :n[b]]))
        def test_zero():
            "Length 0 gives 0"
            o = sol.cross_attention(torch.randn(2, 1, 3, 4), torch.randn(2, 1, 5, 4), torch.randn(2, 1, 5, 4), torch.tensor([0, 5])); close(o[0], torch.zeros(1, 3, 4)); assert o.isfinite().all()
        """,
        """
        def cross_attention(q, k, v, lengths):
            s = q @ k.transpose(-1, -2) / q.shape[-1] ** 0.5
            pad = torch.arange(k.shape[2], device=k.device) >= lengths[:, None]
            w = s.masked_fill(pad[:, None, None], float("-inf")).softmax(-1)
            return torch.nan_to_num(w, nan=0.0) @ v
        """, [], forbid=["scaled_dot_product_attention"])],
"debug": [
    code("Broken generation", """
        `generate` should continue a sequence: nucleus sampling, stop at `eos`, never feed more than `block` tokens to the model. It has **three** bugs. Fix them.
        After its EOS, a row is filled with EOS. Return prompt + `n` new tokens.""",
        """
        @torch.no_grad()
        def generate(model, idx, n, block, eos, top_p=0.9):
            done = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
            for _ in range(n):
                logits = model(idx[:, :block])[:, -1]
                p, order = logits.softmax(-1).sort(descending=True)
                p[p.cumsum(-1) > top_p] = 0
                nxt = torch.multinomial(p, 1).squeeze(1)
                nxt = torch.where(done, eos, nxt)
                done |= nxt == eos
                idx = torch.cat([idx, nxt[:, None]], 1)
            return idx
        """,
        """
        class M:
            def __init__(s, V, f): s.V, s.f, s.T = V, f, 0
            def __call__(s, x): s.T = max(s.T, x.shape[1]); return s.f(x)
        def test_count():
            "Continues a counting sequence past the block size"
            m = M(50, lambda x: 40. * F.one_hot((x + 1) % 50, 50).float()); o = sol.generate(m, torch.tensor([[3], [7]]), 12, 4, 49); close(o, [[3 + i for i in range(13)], [7 + i for i in range(13)]]); assert m.T <= 4
        def test_nucleus():
            "The nucleus is right: includes the token that crosses p"
            P = torch.tensor([.05, .5, .15, .3]).log(); m = M(4, lambda x: P.expand(*x.shape, 4)); o = sol.generate(m, torch.full((4000, 1), 1), 1, 8, 99, top_p=.6)[:, 1]; f = torch.bincount(o, minlength=4) / 4000; close(f, [0, .625, 0, .375], tol=.04)
        def test_eos():
            "Rows end independently"
            m = M(10, lambda x: 40. * F.one_hot((x + 1) % 10, 10).float()); close(sol.generate(m, torch.tensor([[7], [2]]), 4, 8, 9), [[7, 8, 9, 9, 9], [2, 3, 4, 5, 6]])
        """,
        """
        @torch.no_grad()
        def generate(model, idx, n, block, eos, top_p=0.9):
            done = torch.zeros(len(idx), dtype=torch.bool, device=idx.device)
            for _ in range(n):
                logits = model(idx[:, -block:])[:, -1]
                p, order = logits.softmax(-1).sort(descending=True)
                p[p.cumsum(-1) - p >= top_p] = 0
                nxt = order.gather(1, torch.multinomial(p, 1)).squeeze(1)
                nxt = torch.where(done, eos, nxt)
                done |= nxt == eos
                idx = torch.cat([idx, nxt[:, None]], 1)
            return idx
        """, [], debug=True),
    code("Broken DPO", """
        This DPO step runs, but the policy gets worse. There are **three** bugs. Fix them.
        `chosen` and `rejected` are `(ids, mask)`, with mask = 1 on answer tokens. Return the loss as a float.""",
        """
        def dpo_step(policy, ref, opt, chosen, rejected, beta=0.1):
            def logp(model, ids, mask):
                lp = model(ids)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
                return (lp * mask[:, :-1]).sum(-1)
            pc, pr = logp(policy, *chosen), logp(policy, *rejected)
            with torch.no_grad():
                rc, rr = logp(policy, *chosen), logp(policy, *rejected)
            loss = -F.logsigmoid(beta * ((pr - rr) - (pc - rc))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.item()
        """,
        """
        class Tab(nn.Module):
            def __init__(s, V=6): super().__init__(); s.W = nn.Parameter(torch.randn(V, V))
            def forward(s, x): return s.W[x]
        def _lp(m, ids, k): lp = m(ids)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1); return (lp * k[:, 1:]).sum(-1)
        def _d(): k = torch.zeros(5, 7); k[:, 3:] = 1; return (torch.randint(6, (5, 7)), k), (torch.randint(6, (5, 7)), k.clone())
        def test_value():
            "The loss matches the definition"
            p, r = Tab(), Tab(); c, j = _d(); w = -F.logsigmoid(.3 * ((_lp(p, *c) - _lp(r, *c)) - (_lp(p, *j) - _lp(r, *j)))).mean(); close(sol.dpo_step(p, r, torch.optim.SGD(p.parameters(), 0.), c, j, .3), w)
        def test_learns():
            "Preference for chosen increases, the reference stays fixed"
            import copy; p = Tab(); r = copy.deepcopy(p); w = r.W.clone(); c, j = _d(); f = lambda: (_lp(p, *c) - _lp(p, *j)).mean().item(); a = f(); o = torch.optim.SGD(p.parameters(), 1.)
            for _ in range(50): sol.dpo_step(p, r, o, c, j, .5)
            assert f() > a + 1, f"margin {a:.2f} -> {f():.2f}"; close(r.W, w)
        """,
        """
        def dpo_step(policy, ref, opt, chosen, rejected, beta=0.1):
            def logp(model, ids, mask):
                lp = model(ids)[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
                return (lp * mask[:, 1:]).sum(-1)
            pc, pr = logp(policy, *chosen), logp(policy, *rejected)
            with torch.no_grad():
                rc, rr = logp(ref, *chosen), logp(ref, *rejected)
            loss = -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            return loss.item()
        """, [], debug=True)],
"analyse": [
    code("Many variants, one baseline", """
        You tested K variants against a baseline. Write `winners(variants, baseline)` → sorted list of variant indices that are **really** better.

        - `variants`: (K, S) scores, `baseline`: (S,). Same seeds S, higher is better. Compare **paired**
        - the probability of even *one* false winner must stay ≤ 5 % across all K (one-sided; a normal approximation is fine, S ≥ 50)
        - and real improvements must still be found""",
        "def winners(variants, baseline):\n    ...",
        """
        def _mk(K, real, S=60):
            n = torch.randn(S) * 5; v = n + torch.randn(K, S); v[real] += 1.; return v, n + torch.randn(S) * .1
        def test_false():
            "Hardly any false alarms in 300 experiments without an effect"
            f = sum(bool(sol.winners(*_mk(40, []))) for _ in range(300)) / 300; assert f <= .10, f"false alarms in {f:.0%} of experiments"
        def test_power():
            "Finds real improvements"
            h = [len(set(sol.winners(*_mk(40, [3, 17, 25]))) & {3, 17, 25}) for _ in range(50)]; assert sum(h) / 150 > .9, f"found {sum(h)/150:.0%}"
        def test_type():
            "Returns a sorted list of ints"
            w = sol.winners(*_mk(40, [3, 17, 25])); assert isinstance(w, list) and w == sorted(w) and all(type(i) is int for i in w)
        """,
        """
        def winners(variants, baseline):
            d = variants - baseline
            z = d.mean(1) / (d.std(1) / d.shape[1] ** 0.5)
            p = 0.5 * torch.erfc(z / 2 ** 0.5)
            order, out = p.argsort().tolist(), []
            for rank, i in enumerate(order):                 # Holm's step-down procedure
                if p[i] > 0.05 / (len(p) - rank):
                    break
                out.append(i)
            return sorted(out)
        """, []),
    code("Scaling law with broken runs", """
        Write `fit(n, loss)` → `(a, b)` for loss = a · n^(−b). Up to 20 % of runs **crashed**: their loss is far too high (or `nan`). The others have about 1 % noise.
        `b` must be accurate to ±0.01.""",
        "def fit(n, loss):\n    ...",
        """
        def _mk(bad, nan=False):
            a, b = 5 + 10 * torch.rand(1).item(), .05 + .15 * torch.rand(1).item(); n = torch.logspace(4, 9, 25); l = a * n ** -b * (1 + .01 * torch.randn(25)); i = torch.randperm(25)[:bad]; l[i] *= 1.5 + 3 * torch.rand(bad)
            if nan: l[i[0]] = float("nan")
            return n, l, a, b
        def test_clean():
            "Without broken runs"
            n, l, a, b = _mk(0); A, B = sol.fit(n, l); close(B, b, tol=.01); close(A / a, 1., tol=.15)
        def test_robust():
            "With 20 % broken runs, in 20 of 20 cases"
            e = []
            for i in range(20): n, l, a, b = _mk(5, i % 2 == 0); e.append(abs(float(sol.fit(n, l)[1]) - b))
            assert max(e) < .01, f"largest error in b: {max(e):.3f}"
        """,
        """
        def fit(n, loss):
            ok = loss.isfinite()
            x, y = n[ok].double().log(), loss[ok].double().log()
            i, j = torch.triu_indices(len(x), len(x), 1)
            b = ((y[j] - y[i]) / (x[j] - x[i])).median()        # robust start (Theil-Sen)
            a = (y - b * x).median()
            keep = (y - a - b * x).abs() < 0.05                 # then least squares on the good runs
            x, y = x[keep], y[keep]
            b = ((x - x.mean()) * (y - y.mean())).sum() / ((x - x.mean()) ** 2).sum()
            return (y.mean() - b * x.mean()).exp().item(), -b.item()
        """, [])],
"train": [
    code("Associative recall", """
        A sequence consists of 8 pairs `key value`, followed by one of those keys. The model must name its value.
        Keys are 0 to 15 (all different within a sequence), values are 16 to 31.

        Write `solve(get_batch)` → trained model. `get_batch(n)` returns `(x, y)` with x (n, 17), y (n,). Your model maps x to (n, 32) logits. Target: **≥ 97 %** accuracy in 90 seconds.""",
        "def solve(get_batch):\n    ...\n    return model",
        """
        def _b(n):
            k = torch.rand(n, 16, device=DEVICE).argsort(1)[:, :8]; v = torch.randint(16, 32, (n, 8), device=DEVICE); i = torch.randint(8, (n, 1), device=DEVICE); return torch.cat([torch.stack([k, v], 2).flatten(1), k.gather(1, i)], 1), v.gather(1, i)[:, 0]
        def test_acc():
            "≥ 97 % on new sequences within 90 seconds"
            import time; t = time.time(); m = sol.solve(_b); s = time.time() - t; m.eval(); x, y = _b(5000)
            with torch.no_grad(): a = (m(x).argmax(-1) == y).float().mean().item()
            RESULT["accuracy"] = a; assert a >= .97 and s < 95, f"{a:.1%} in {s:.0f}s"; return f"{a:.1%} in {s:.0f}s"
        """,
        """
        class Net(nn.Module):
            # Recall is a lookup: query = the asked key, keys = the 8 keys, values = their neighbours.
            def __init__(self, dim=64):
                super().__init__()
                self.q, self.k, self.v = nn.Embedding(32, dim), nn.Embedding(32, dim), nn.Embedding(32, dim)
                self.out = nn.Linear(dim, 32)
            def forward(self, x):
                q, k, v = self.q(x[:, -1:]), self.k(x[:, 0:16:2]), self.v(x[:, 1:16:2])
                return self.out((q @ k.transpose(1, 2) / 8).softmax(-1) @ v)[:, 0]

        def solve(get_batch):
            m = Net().to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.0)
            for step in range(2000):
                x, y = get_batch(512)
                loss = F.cross_entropy(m(x), y)
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 50 == 0: track(step, loss=loss.item())
                if loss.item() < 0.005: break
            return m
        """, [], timeout=140),
    code("Sort by attention", """
        Write `solve(get_batch)` → trained model that sorts 12 numbers (0 to 31, duplicates allowed).
        `get_batch(n)` returns `(x, y)`, both (n, 12); y is x sorted. Your model maps x to (n, 12, 32) logits, all at once. Target: **≥ 97 %** of all positions right in 90 seconds.""",
        "def solve(get_batch):\n    ...\n    return model",
        """
        def _b(n): x = torch.randint(32, (n, 12), device=DEVICE); return x, x.sort(1).values
        def test_acc():
            "≥ 97 % on new sequences within 90 seconds"
            import time; t = time.time(); m = sol.solve(_b); s = time.time() - t; m.eval(); x, y = _b(5000)
            with torch.no_grad(): a = (m(x).argmax(-1) == y).float().mean().item()
            RESULT["accuracy"] = a; assert a >= .97 and s < 95, f"{a:.1%} in {s:.0f}s"; return f"{a:.1%} in {s:.0f}s"
        """,
        """
        class Net(nn.Module):
            def __init__(self, dim=128):
                super().__init__()
                self.tok, self.pos = nn.Embedding(32, dim), nn.Parameter(torch.randn(12, dim) * 0.02)
                layer = nn.TransformerEncoderLayer(dim, 4, 4 * dim, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
                self.enc = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)     # no causal mask: sorting needs everything
                self.out = nn.Linear(dim, 32)
            def forward(self, x):
                return self.out(self.enc(self.tok(x) + self.pos))

        def solve(get_batch):
            m, n = Net().to(DEVICE), 2500
            opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
            for step in range(n):
                for g in opt.param_groups: g["lr"] = 1e-3 * (1 - step / n) + 1e-5
                x, y = get_batch(256)
                loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten())
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 50 == 0: track(step, loss=loss.item())
            return m
        """, [], timeout=140)],
}
SLOTS = {"build": "Build", "debug": "Debug", "analyse": "Analyse", "train": "Train"}

CAPSTONE = code("Your research project", """
    A question of your own, an experiment, an honest claim. The domain: a character-level language model on Python's docs with a budget of **3 million training tokens** per run.

    1. `run(cfg, data, seed)` trains and returns a model: (B, T) ids → logits, T ≤ 128. `data.batch(n, block)` gives training data and counts your tokens, `data.dev(n, block)` gives development data for free
    2. `BASELINE` and `PROPOSED` are your configs. Find something that really helps
    3. `CLAIM`: by how much PROPOSED lowers the loss (nats), averaged over seeds
    4. `REPORT`: hypothesis, finding, limitation. At least 80 characters each

    **What gets checked.** The app reruns both configs with 3 fresh seeds on a hidden split. Your baseline must be fair (loss ≤ 2.15). PROPOSED must reach **≤ 1.45** and beat the baseline by at least 2 standard errors. Your claim must be within ±0.06.
    """,
    """
    BASELINE = dict(lr=1e-3)
    PROPOSED = dict(lr=1e-3)


    def run(cfg, data, seed):
        torch.manual_seed(seed)
        model = TinyGPT(data.vocab, block=128, dim=128, layers=2).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        while data.left >= 64 * 128:
            x, y = data.batch(64, 128)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward(); opt.step()
        return model


    def dev_loss(cfg, seed):
        data = Data()
        model = run(cfg, data, seed)
        with torch.no_grad():
            return sum(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item() for x, y in (data.dev(64, 128) for _ in range(10))) / 10


    # Experiment here, with "Run". Comment it out before you submit.
    # for cfg in (BASELINE, PROPOSED):
    #     print(cfg, [round(dev_loss(cfg, s), 3) for s in range(3)])

    CLAIM = 0.0
    REPORT = dict(
        hypothesis="",
        finding="",
        limitation="",
    )
    """,
    """
    def test_report():
        "Hypothesis, finding and limitation are written down"
        r = sol.REPORT; short = [k for k in ("hypothesis", "finding", "limitation") if len(str(r.get(k, "")).strip()) < 80]; assert not short, "too short: " + ", ".join(short); RESULT["report"] = {k: str(r[k]).strip() for k in ("hypothesis", "finding", "limitation")}
    def test_claim():
        "The claim survives an independent rerun"
        L = {"base": [], "prop": []}
        for s in range(3):
            for name, cfg in (("base", sol.BASELINE), ("prop", sol.PROPOSED)):
                m = sol.run(dict(cfg), labkit_Data(), 1000 + 77 * SEED + s); L[name].append(labkit_hidden(m)); print(f"seed {s}  {name}  {L[name][-1]:.3f}")
        b, p = torch.tensor(L["base"]), torch.tensor(L["prop"]); d = b - p; se = (d.std() / 3 ** .5).item(); RESULT.update(baseline=L["base"], proposed=L["prop"], gain=d.mean().item(), se=se, claim=float(sol.CLAIM), configs=dict(baseline=repr(sol.BASELINE), proposed=repr(sol.PROPOSED)))
        assert b.mean() <= 2.15, f"your baseline is weak: {b.mean():.3f} (at most 2.15)"
        assert p.mean() <= 1.45, f"PROPOSED reaches {p.mean():.3f}, target 1.45"
        assert d.mean() > 2 * se and d.mean() > 0, f"gain {d.mean():.3f} ± {se:.3f} is not solid"
        assert abs(d.mean().item() - float(sol.CLAIM)) <= .06, f"you claim {float(sol.CLAIM):.3f}, the rerun measured {d.mean():.3f}"
        return f"baseline {b.mean():.3f}, proposed {p.mean():.3f}, gain {d.mean():.3f} ± {se:.3f}"
    """,
    """
    BASELINE = dict(lr=1e-3, sched=False, dim=128, layers=2, batch=64)
    PROPOSED = dict(lr=3e-3, sched=True, dim=256, layers=4, batch=24)


    def run(cfg, data, seed):
        torch.manual_seed(seed)
        model = TinyGPT(data.vocab, block=128, dim=cfg["dim"], layers=cfg["layers"]).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], betas=(0.9, 0.98), weight_decay=0.1)
        total, n = data.left, cfg["batch"]
        while data.left >= n * 128:
            t = 1 - data.left / total
            f = min(1, t / 0.05 + 0.02) * (0.5 * (1 + math.cos(math.pi * t)) + 0.01) if cfg["sched"] else 1
            for g in opt.param_groups: g["lr"] = cfg["lr"] * f
            x, y = data.batch(n, 128)
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        return model


    CLAIM = 0.52
    REPORT = dict(hypothesis="x" * 90, finding="y" * 90, limitation="z" * 90)
    """, [], forbid=["char_data", "corpus", "topics", "pydoc_data", "labkit", "labkit_Data", "labkit_hidden", "labkit_hidden_ids"], timeout=900)

for slot, tasks in PRACTICAL.items():
    for i, t in enumerate(tasks):
        t["id"] = f"exam.{slot}.{i}"
CAPSTONE["id"] = "exam.capstone"
ALL = {t["id"]: t for ts in PRACTICAL.values() for t in ts} | {CAPSTONE["id"]: CAPSTONE}


def draw(seed):
    r = random.Random(f"practical-{seed}")
    return [r.choice(ts)["id"] for ts in PRACTICAL.values()]
