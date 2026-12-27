from ..dsl import *

world("posttraining", "Post-training", "SFT, LoRA, reward models, DPO, RL: from text predictor to assistant.", "Post-training and fine-tuning", [
quest("sft", "Supervised fine-tuning", 14, [
    card("Teach by example", """
        Same loss as pre-training, on conversations. One difference: only the **assistant's** tokens count.

        If you train on the prompts too, the model also learns to imitate users."""),
    code("The off-by-one that ruins fine-tunes", """
        This SFT loss runs, and looks plausible. It is wrong in **two** places.

        - `logits`: (B, T, V), `ids`: (B, T), `mask`: (B, T), 1 where a token is to be learned
        - wanted: average loss over all learned tokens, each predicted from the position **before** it""",
        """
        def sft_loss(logits, ids, mask):
            logp = logits[:, :-1].log_softmax(-1)
            tok = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
            tok = tok * mask[:, :-1]
            return -tok.mean()
        """,
        """
        def _ref(l, i, m):
            t = i[:, 1:].clone(); t[m[:, 1:] == 0] = -100; return F.cross_entropy(l[:, :-1].flatten(0, 1), t.flatten())
        def test_value():
            "Equals the mean over learned tokens"
            l, i = torch.randn(3, 8, 11), torch.randint(11, (3, 8)); m = (torch.rand(3, 8) > .5).long(); m[0] = 0; close(sol.sft_loss(l, i, m), _ref(l, i, m))
        def test_first_token():
            "The first answer token is learned, the token after the answer is not"
            l = torch.zeros(1, 5, 4, requires_grad=True); sol.sft_loss(l, torch.tensor([[0, 1, 2, 3, 0]]), torch.tensor([[0, 0, 1, 1, 0]])).backward()
            r = l.grad[0].abs().sum(-1) > 0; assert r.tolist() == [False, True, True, False, False], f"positions with gradient: {r.tolist()}"
        def test_empty():
            "A batch without learned tokens gives 0, not NaN"
            close(sol.sft_loss(torch.randn(1, 4, 5), torch.zeros(1, 4).long(), torch.zeros(1, 4)), 0.)
        """,
        """
        def sft_loss(logits, ids, mask):
            logp = logits[:, :-1].log_softmax(-1)
            tok = logp.gather(-1, ids[:, 1:, None]).squeeze(-1)
            m = mask[:, 1:].to(tok.dtype)                 # the mask belongs to the *target*
            return -(tok * m).sum() / m.sum().clamp(min=1)
        """, ["Write down T = 5 on paper: which logit predicts which id, and which mask entry describes that id?", "`.mean()` divides by how many tokens?"], debug=True),
    choice("LIMA fine-tuned a 65B model on just 1,000 curated examples and got a decent assistant. What does this suggest?",
        ["Pre-training is optional", "Most knowledge comes from pre-training; SFT mainly selects style and format", "More SFT data always hurts", "1,000 is the optimal number"], 1,
        "Quality and diversity beat volume in SFT. New capabilities rarely come from this phase alone."),
]),
quest("lora", "LoRA: train 1 %", 16, [
    card("Low-rank patches", """
        Freeze the big matrix W. Learn a small detour next to it: **B·A**, with rank r.

        A starts random, **B starts at zero**, so at step 0 the model is unchanged. After training you can fold B·A into W: no extra cost at inference."""),
    number("A 4096 × 4096 layer gets a LoRA with rank 16. How many trainable parameters?", 131072, "16 · (4096 + 4096) = 131,072. That is 0.8 % of 16.8 million.", tol=0.001),
    code("LoRA layer", """
        Write `class LoRALinear(nn.Module)` with `__init__(base: nn.Linear, r, alpha)`:

        - output: `base(x) + (alpha / r) · x Aᵀ Bᵀ` with `A`: (r, in), `B`: (out, r) as `nn.Parameter`
        - the base is frozen; `B` starts at zero, `A` does not
        - `merge()` returns a plain `nn.Linear` that behaves identically""",
        """
        class LoRALinear(nn.Module):
            def __init__(self, base, r, alpha):
                super().__init__()
                ...

            def forward(self, x):
                ...

            def merge(self):
                ...
        """,
        """
        def _train(l, n=20):
            o = torch.optim.SGD([p for p in l.parameters() if p.requires_grad], .1)
            for _ in range(n): o.zero_grad(); (l(torch.randn(8, l.A.shape[1])) - 1).pow(2).mean().backward(); o.step()
        def test_identity():
            "Unchanged behaviour before training"
            b = nn.Linear(6, 5); x = torch.randn(4, 6); want = b(x).detach(); close(sol.LoRALinear(b, 2, 4)(x), want)
        def test_trainable():
            "Only A and B are trainable"
            l = sol.LoRALinear(nn.Linear(6, 5), 2, 4); t = {n: tuple(p.shape) for n, p in l.named_parameters() if p.requires_grad}; assert t == {"A": (2, 6), "B": (5, 2)}, t
        def test_learns():
            "Both matrices move, the base does not"
            b = nn.Linear(6, 5); w = b.weight.clone(); l = sol.LoRALinear(b, 2, 4); a = l.A.clone(); _train(l); close(b.weight, w); assert l.B.abs().sum() > 0 and not torch.equal(l.A, a)
        def test_scale():
            "Scaling by alpha / r"
            b = nn.Linear(3, 2, bias=False); l = sol.LoRALinear(b, 2, 8)
            with torch.no_grad(): l.A.fill_(1.); l.B.fill_(1.)
            x = torch.ones(1, 3); close(l(x) - b(x), torch.full((1, 2), 4. * 3 * 2))
        def test_merge():
            "merge() gives an equivalent nn.Linear and leaves the original intact"
            b = nn.Linear(6, 5); l = sol.LoRALinear(b, 2, 4); _train(l); w = b.weight.clone(); m = l.merge(); x = torch.randn(7, 6); assert type(m) is nn.Linear; close(m(x), l(x), tol=1e-3); close(b.weight, w)
        """,
        """
        class LoRALinear(nn.Module):
            def __init__(self, base, r, alpha):
                super().__init__()
                self.base = base.requires_grad_(False)
                self.scale = alpha / r
                self.A = nn.Parameter(torch.randn(r, base.in_features) / r ** 0.5)
                self.B = nn.Parameter(torch.zeros(base.out_features, r))

            def forward(self, x):
                return self.base(x) + self.scale * (x @ self.A.T) @ self.B.T

            @torch.no_grad()
            def merge(self):
                import copy
                out = copy.deepcopy(self.base)
                out.weight += self.scale * self.B @ self.A
                return out
        """, ["`requires_grad_(False)` works on whole modules.", "What would happen to the gradients if A *and* B were zero?", "x Aᵀ Bᵀ = x (B A)ᵀ. Which matrix do you add to `base.weight`?"]),
]),
quest("reward", "Turn taste into numbers", 14, [
    card("People compare better than they score", """
        *Rate this 1 to 10* is noisy. *A or B?* is reliable.

        Bradley–Terry turns comparisons into scores: **P(A beats B) = σ(r_A − r_B)**. Train a model to give r. That is a reward model."""),
    number("Reward model: r(A) = 2.0 and r(B) = 1.0. With what probability is A preferred?", 0.731, "σ(1) = 0.731. Only the difference counts: 102 versus 101 means the same."),
    code("Learn hidden taste", """
        Write `fit_rewards(pairs, n)`.

        - `pairs`: (M, 2) long tensor, each row `(winner, loser)`, items numbered 0 to n−1
        - return (n,) rewards with mean 0 that maximise the Bradley–Terry likelihood, with a small L2 penalty so that unbeaten items stay finite
        - outcomes are noisy, and not every pair was compared""",
        """
        def fit_rewards(pairs, n):
            ...
        """,
        """
        def _mk(n, M):
            r = torch.randn(n) * 1.5; r -= r.mean(); i, j = torch.randint(n, (M,)), torch.randint(n, (M,)); k = i != j; i, j = i[k], j[k]; w = torch.rand(len(i)) < torch.sigmoid(r[i] - r[j]); return r, torch.where(w[:, None], torch.stack([i, j], 1), torch.stack([j, i], 1))
        def test_recover():
            "Recovers the hidden scores (correlation above 0.97)"
            r, p = _mk(20, 6000); e = sol.fit_rewards(p, 20).detach(); c = torch.corrcoef(torch.stack([r, e]))[0, 1].item(); assert c > .97, f"correlation {c:.3f}"; close(e.mean(), 0., tol=1e-3)
        def test_scale():
            "The scale is right too, not just the ranking"
            r, p = _mk(10, 20000); e = sol.fit_rewards(p, 10).detach(); assert (e - r).abs().max() < .3, f"largest error {(e-r).abs().max():.2f}"
        def test_finite():
            "An unbeaten item stays finite"
            e = sol.fit_rewards(torch.tensor([[0, 1], [0, 2], [1, 2]]), 3); assert e.isfinite().all() and e[0] > e[1] > e[2] and e.abs().max() < 20
        """,
        """
        def fit_rewards(pairs, n):
            r = torch.zeros(n, requires_grad=True)
            opt = torch.optim.Adam([r], lr=0.1)
            for _ in range(400):
                loss = -F.logsigmoid(r[pairs[:, 0]] - r[pairs[:, 1]]).mean() + 1e-4 * r.pow(2).sum()
                opt.zero_grad(); loss.backward(); opt.step()
            return (r - r.mean()).detach()
        """, ["This is logistic regression where the input is a pair of ids.", "Loss = −mean log σ(r_winner − r_loser) + λ·Σr²"]),
]),
quest("dpo", "DPO: skip the reward model", 16, [
    card("Preference, directly", """
        DPO trains the policy directly on pairs *(chosen, rejected)*. It asks: compared with a frozen **reference** model, did you raise the chosen answer more than the rejected one?

        β controls the leash: high β stays close to the reference."""),
    code("DPO loss", """
        Write two functions:

        - `seq_logp(logits, ids, mask)` → (B,): **sum** of log-probs of the masked tokens, with the usual shift
        - `dpo_loss(pc, pr, rc, rr, beta)` → scalar. Policy and reference log-probs for chosen and rejected:
          `−log σ(β · ((pc − rc) − (pr − rr)))`, averaged

        Must stay stable for differences in the thousands.""",
        """
        def seq_logp(logits, ids, mask):
            ...

        def dpo_loss(pc, pr, rc, rr, beta=0.1):
            ...
        """,
        """
        def test_logp():
            "Sequence log-probability: sum, shift, mask"
            l, i = torch.randn(2, 6, 9), torch.randint(9, (2, 6)); m = torch.tensor([[0, 0, 1, 1, 1, 0], [0, 1, 1, 0, 0, 0]]); lp = l.log_softmax(-1)
            want = [sum(lp[b, t - 1, i[b, t]].item() for t in range(1, 6) if m[b, t]) for b in range(2)]; close(sol.seq_logp(l, i, m), want)
        def test_start():
            "Policy = reference gives log 2"
            a, b = torch.randn(5), torch.randn(5); close(sol.dpo_loss(a, b, a, b, .1), math.log(2))
        def test_value():
            "The value is right"
            close(sol.dpo_loss(torch.tensor([-5.]), torch.tensor([-9.]), torch.tensor([-6.]), torch.tensor([-7.]), .5), -math.log(1 / (1 + math.exp(-1.5))))
        def test_direction():
            "Gradient raises chosen and lowers rejected"
            c, r = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True); sol.dpo_loss(c, r, torch.zeros(1), torch.zeros(1), 1.).backward(); assert c.grad < 0 < r.grad
        def test_stable():
            "No infinity for extreme values"
            close(sol.dpo_loss(torch.tensor([-5000.]), torch.tensor([0.]), torch.tensor([0.]), torch.tensor([0.]), 1.), 5000., tol=1.)
        """,
        """
        def seq_logp(logits, ids, mask):
            logp = logits[:, :-1].log_softmax(-1).gather(-1, ids[:, 1:, None]).squeeze(-1)
            return (logp * mask[:, 1:]).sum(-1)

        def dpo_loss(pc, pr, rc, rr, beta=0.1):
            return -F.logsigmoid(beta * ((pc - rc) - (pr - rr))).mean()
        """, ["You fixed almost the same function in the SFT quest. Sum instead of mean.", "`sigmoid(-5000)` is 0 and log 0 is −∞. PyTorch has a combined, stable function."]),
    choice("During DPO you see: the margin grows, but the log-prob of the **chosen** answers falls as well. What does this mean?", ["Impossible, there is a bug", "Normal: the loss only cares about the difference, but watch for degenerate text", "β is too high", "The reference model is being trained"], 1, "A known DPO behaviour. The loss is satisfied if the rejected one falls faster. That is why you look at samples, not only at the loss."),
]),
quest("bandit", "A slot machine that learns", 14, [
    card("Reinforcement learning without the fog", """
        Three slot machines, and you do not know which one pays best. Your **policy** is one score per machine, softmax makes chances of them.

        Pull one, look at the reward. Better than usual? Raise its score. Worse? Lower it. That is all.

        With a language model, *machine* becomes *answer*. The formula stays.""",
        formula=[("z", "The scores, one per machine. The policy is softmax(z)."), (" ← z + ", None), ("lr", "Step size."), (" · ", None), ("(r − b)", "Surprise: reward minus what you usually get. Positive = more of this."), (" · ", None), ("(onehot(a) − p)", "Push the chosen machine a up and all others down, so the chances still sum to 1.")]),
    number("Two machines with chances 0.5 each. You pull machine 1, reward 1, baseline 0, lr = 1. By how much does the score of machine **1** rise?", .5, "(1 − 0) · (1 − 0.5) = 0.5. The other one falls by 0.5. If the machine already had a chance of 0.99, the push would be only 0.01.", .001),
    code("Learn to gamble", """
        - `update(z, a, r, b, lr)` → new scores, following the formula on the card
        - `play(pull, n, steps, lr=0.1)` → final chances (n,). Start with scores 0. Each step: sample a machine from the policy, call `pull(a)` for the reward, update. Baseline = average of all rewards **so far**, before this one (0 at the start)""",
        """
        def update(z, a, r, b, lr):
            p = z.softmax(0)
            ...

        def play(pull, n, steps, lr=0.1):
            z = torch.zeros(n)
            ...
            return z.softmax(0)
        """,
        """
        def test_update():
            "update follows the formula"
            z = torch.tensor([0., 0., math.log(2)]); close(sol.update(z, 2, 3., 1., .5), z + torch.tensor([-.25, -.25, .5]))
        def test_direction():
            "It equals the gradient of log π(a) · advantage"
            z = torch.randn(5, requires_grad=True); g, = torch.autograd.grad(z.log_softmax(0)[3] * (2. - .5), z); close(sol.update(z.detach(), 3, 2., .5, 1.), z.detach() + g)
        def test_learns():
            "Finds the best machine, even if all rewards are positive"
            m = [5., 6., 5.5]; p = sol.play(lambda a: m[int(a)] + torch.randn(()).item() * .5, 3, 3000); assert p.argmax() == 1 and p[1] > .8, p; return f"chance of the best machine: {p[1]:.0%}"
        """,
        """
        def update(z, a, r, b, lr):
            p = z.softmax(0)
            chosen = F.one_hot(torch.as_tensor(a), len(z)).to(z.dtype)
            return z + lr * (r - b) * (chosen - p)

        def play(pull, n, steps, lr=0.1):
            z = torch.zeros(n)
            total = 0.0
            for step in range(steps):
                a = torch.multinomial(z.softmax(0), 1).item()
                r = pull(a)
                z = update(z, a, r, total / step if step else 0.0, lr)
                total += r
            return z.softmax(0)
        """, ["`torch.multinomial(p, 1).item()` draws a machine according to the chances.", "Keep the sum of the rewards. The average is sum / number of steps so far."], xp=40),
]),
quest("rl", "Learning from reward", 20, [
    card("Policy gradient in one line", """
        Sample answers. Give each a reward. Make good ones more likely, bad ones less: **∇ log π(answer) · advantage**.

        Advantage = reward minus a *baseline*. GRPO takes several answers to the same prompt and uses the group's average as baseline. No value network needed."""),
    lab("Why a baseline?", "A one-step policy with 5 actions, rewards from 100 to 104. We estimate the gradient with and without subtracting the average reward.",
        "What does the baseline change?", ["The expected gradient, so it learns something else", "Only the variance: same direction on average, far less noise", "Nothing measurable"], 1,
        "The expected gradient stays the same, since E[∇ log π] = 0. The noise drops by orders of magnitude. Without a baseline, *every* sampled action gets pushed up, because all rewards are positive.",
        """
        rewards = torch.tensor([100., 101., 102., 103., 104.])
        logits = torch.zeros(5)
        p = logits.softmax(0)
        a = torch.multinomial(p, 200_000, replacement=True)
        score = F.one_hot(a, 5).float() - p              # gradient of log pi(a) w.r.t. the logits
        for name, base in {"no baseline": 0.0, "baseline": rewards[a].mean()}.items():
            g = score * (rewards[a] - base)[:, None]
            print(f"{name:12s} mean gradient {[round(v, 1) for v in g.mean(0).tolist()]}   noise per sample {g.std(0).mean():.1f}")
        """),
    code("GRPO core", """
        Write two functions:

        - `advantages(rewards, group)`: `rewards` (B,), `group` (B,) prompt ids. Per group: (r − mean) / (std + 1e-6), with std **without** Bessel correction. A group with identical rewards gives exactly 0
        - `clipped_loss(logp_new, logp_old, adv, eps=0.2)`: PPO's clipped objective as a loss to minimise: ratio = exp(new − old), take the pessimistic minimum, average""",
        """
        def advantages(rewards, group):
            ...

        def clipped_loss(logp_new, logp_old, adv, eps=0.2):
            ...
        """,
        """
        def test_adv():
            "Normalised per group, in the original order"
            r, g = torch.tensor([1., 10., 3., 10., 5., 40.]), torch.tensor([7, 2, 7, 2, 7, 2]); a = sol.advantages(r, g); s = math.sqrt(8 / 3); close(a, [-2 / s, -10 / math.sqrt(200), 0., -10 / math.sqrt(200), 2 / s, 20 / math.sqrt(200)], tol=1e-3)
        def test_same():
            "If all answers score the same, there is nothing to learn"
            close(sol.advantages(torch.full((4,), .1), torch.tensor([0, 0, 0, 1])), torch.zeros(4), tol=1e-3)
        def test_loss():
            "The clipped loss has the right value"
            n, o, a = torch.tensor([.5, -.5, .5, -.5]), torch.zeros(4), torch.tensor([1., 1., -1., -1.]); e = math.exp(.5); close(sol.clipped_loss(n, o, a), -(1.2 + 1 / e - e - .8) / 4)
        def test_grad():
            "No more push once a good answer has moved far enough"
            n = torch.tensor([.5, 0.], requires_grad=True); sol.clipped_loss(n, torch.zeros(2), torch.tensor([1., 1.])).backward(); assert n.grad[0] == 0 and n.grad[1] < 0
        """,
        """
        def advantages(rewards, group):
            _, g = group.unique(return_inverse=True)
            n = torch.bincount(g).to(rewards.dtype)
            mean = torch.zeros_like(n).index_add_(0, g, rewards) / n
            var = torch.zeros_like(n).index_add_(0, g, (rewards - mean[g]) ** 2) / n
            return (rewards - mean[g]) / (var.sqrt()[g] + 1e-6)

        def clipped_loss(logp_new, logp_old, adv, eps=0.2):
            ratio = (logp_new - logp_old).exp()
            return -torch.minimum(ratio * adv, ratio.clamp(1 - eps, 1 + eps) * adv).mean()
        """, ["A loop over `group.unique()` is fine here.", "Take the minimum *after* multiplying by the advantage. For negative advantages the order flips."]),
]),
quest("reason", "Teach it to think", 16, [
    card("Reward the answer, not the path", """
        Reasoning models like DeepSeek-R1 are trained with rewards a program can check: is the final number right? Does the format hold?

        Nobody grades the thinking itself. Longer reasoning emerges because it wins more often. And every gap in your checker **will** be found."""),
    code("A reward nobody can cheat", """
        Write `reward(text, truth)` for outputs like `<think>…</think><answer>42</answer>`.

        - wrong format: **0.0**. The whole text (ignoring outer whitespace) must be exactly one think block, then exactly one answer block, with only whitespace between them
        - right format, wrong or unreadable number: **0.1**
        - right format and number: **1.0**. `1,000`, `1000.0` and ` 1000 ` are equal
        - `truth` is a number. Never use `eval`: the model writes this text""",
        """
        def reward(text, truth):
            ...
        """,
        """
        def _t(a, b="hm"): return f"<think>{b}</think><answer>{a}</answer>"
        def test_basic():
            "Right, wrong, and no format"
            assert sol.reward(_t("42"), 42) == 1 and sol.reward(_t("41"), 42) == .1 and sol.reward("42", 42) == 0
        def test_numbers():
            "Different spellings of the same number, newlines in the thinking"
            assert all(sol.reward(_t(a, "a\\nb"), 1000) == 1 for a in ("1,000", "1000.0", " 1000 ")); assert sol.reward(_t("-0.5"), -.5) == 1; assert sol.reward("  " + _t("7") + "\\n", 7) == 1
        def test_hacks():
            "Guessing several answers earns nothing"
            assert sol.reward(_t("1") + "<answer>42</answer>", 42) == 0, "two answers"; assert sol.reward("<think>a</think><think>b</think><answer>42</answer>", 42) == 0, "two think blocks"; assert sol.reward(_t("41</answer><answer>42"), 42) == 0, "nested answers"; assert sol.reward(_t("42") + " or 43", 42) == 0, "text after the answer"
        def test_garbage():
            "Unreadable answers never crash the training run"
            assert all(sol.reward(_t(a), 42) == .1 for a in ("", "41 or 42", "nan", "inf", "6*7", "forty-two"))
        """,
        """
        import re

        def reward(text, truth):
            m = re.fullmatch(r"<think>(.*?)</think>\\s*<answer>(.*?)</answer>", text.strip(), re.DOTALL)
            if not m or any(tag in part for part in m.groups() for tag in ("<think>", "</think>", "<answer>", "</answer>")):
                return 0.0
            try:
                value = float(m[2].strip().replace(",", ""))
            except ValueError:
                return 0.1
            return 1.0 if abs(value - truth) < 1e-6 else 0.1
        """, ["`re.fullmatch` with `re.DOTALL` checks the whole text.", "A lazy `.*?` can still swallow tags when the rest demands it. Check the captured parts for tags."]),
    number("A model solves a task with probability 0.6 per try. You sample 5 answers and take the majority (all wrong ones agree, worst case). How often is the majority right?", 0.683, "P(≥ 3 of 5) = 10·0.6³·0.4² + 5·0.6⁴·0.4 + 0.6⁵ = 0.683. Self-consistency: more thinking at test time buys accuracy.", .01),
    choice("GRPO run: the mean reward climbs to 0.1 and stays there, and the reward std within each group is 0. What is going on?",
        ["Training converged, all good", "Every answer gets the format reward and none is right, so there is no signal left", "The learning rate is too low", "The KL is too high"], 1,
        "No spread within a group = zero advantage = zero gradient. Use easier tasks first, or more samples per prompt, so that at least one is right."),
]),
quest("boss", "Boss: Align it, gently", 45, [
    code("RL with a leash", """
        You get a small language model and a black-box reward for whole sequences. Raise the reward **without** drifting far from the original.

        Write `post_train(policy, ref, reward_fn)` and return the policy.
        - `ref` is a frozen copy. `reward_fn(ids)`: (B, 17) → (B,)
        - sequences start with token 0, then 16 sampled tokens
        - targets: average reward **≥ 0.55** (starts near 0.25), KL(policy‖ref) **≤ 0.60 nats per token**
        - 60 seconds

        The reward has a loophole. If your KL explodes, look at your samples.""",
        """
        @torch.no_grad()
        def sample(model, n, length=16):
            x = torch.zeros(n, 1, dtype=torch.long, device=DEVICE)
            for _ in range(length):
                x = torch.cat([x, torch.multinomial(model(x)[:, -1].softmax(-1), 1)], 1)
            return x


        def post_train(policy, ref, reward_fn):
            ...
            return policy
        """,
        """
        V = 16
        def _smp(m, n):
            x = torch.zeros(n, 1, dtype=torch.long, device=DEVICE)
            with torch.no_grad():
                for _ in range(16): x = torch.cat([x, torch.multinomial(m(x)[:, -1].softmax(-1), 1)], 1)
            return x
        def _kl(p, r, x):
            with torch.no_grad(): a, b = p(x[:, :-1]).log_softmax(-1), r(x[:, :-1]).log_softmax(-1); return (a.exp() * (a - b)).sum(-1).mean().item()
        def test_boss():
            "Reward up, model still itself, within 60 seconds"
            import copy, time; g = torch.Generator().manual_seed(SEED + 5); P = (1.2 * torch.randn(V, V, generator=g)).softmax(1).to(DEVICE); good = torch.randperm(V, generator=g)[:4].to(DEVICE)
            m = TinyGPT(V, block=16, dim=64, layers=2).to(DEVICE); o = torch.optim.AdamW(m.parameters(), 3e-3)
            for i in range(400):
                x = torch.zeros(128, 1, dtype=torch.long, device=DEVICE)
                for _ in range(16): x = torch.cat([x, torch.multinomial(P[x[:, -1]], 1)], 1)
                l = F.cross_entropy(m(x[:, :-1]).flatten(0, 1), x[:, 1:].flatten()); o.zero_grad(); l.backward(); o.step()
            ref = copy.deepcopy(m).requires_grad_(False).eval()
            rf = lambda ids: torch.isin(ids[:, 1:], good).float().mean(1)
            r0 = rf(_smp(ref, 2000)).mean().item(); t = time.time(); p = sol.post_train(m, ref, rf); s = time.time() - t; x = _smp(p, 2000); r1, k = rf(x).mean().item(), _kl(p, ref, x)
            RESULT.update(reward=r1, kl=k); msg = f"reward {r0:.2f} -> {r1:.2f}, KL {k:.2f} nats/token, {s:.0f}s"; assert r1 >= .55 and k <= .60 and s < 65, msg; return msg
        def test_stretch_pareto():
            "Bonus: reward ≥ 0.58 with KL ≤ 0.45"
            assert RESULT.get("reward", 0) >= .58 and RESULT.get("kl", 9) <= .45, f"reward {RESULT.get('reward', 0):.2f}, KL {RESULT.get('kl', 9):.2f}"
        """,
        """
        @torch.no_grad()
        def sample(model, n, length=16):
            x = torch.zeros(n, 1, dtype=torch.long, device=DEVICE)
            for _ in range(length):
                x = torch.cat([x, torch.multinomial(model(x)[:, -1].softmax(-1), 1)], 1)
            return x


        def post_train(policy, ref, reward_fn):
            V = ref(torch.zeros(1, 1, dtype=torch.long, device=DEVICE)).shape[-1]
            # 1. Ask the black box about samples and fit a small reward model: what is each token worth?
            x = torch.cat([sample(ref, 2048) for _ in range(4)])
            counts = F.one_hot(x[:, 1:], V).float().mean(1)
            value = torch.linalg.lstsq(counts.T @ counts + 1e-4 * torch.eye(V, device=DEVICE), counts.T @ reward_fn(x)).solution
            # 2. The best policy under a KL limit is known in closed form: ref * exp(value / beta)
            goal = lambda ids, lam: (ref(ids).log_softmax(-1) + lam * value).log_softmax(-1)
            lo, hi = 0.0, 20.0
            for _ in range(20):                               # find the strength that costs 0.36 nats
                lam = (lo + hi) / 2
                p = goal(x[:, :-1], lam)
                kl = (p.exp() * (p - ref(x[:, :-1]).log_softmax(-1))).sum(-1).mean()
                lo, hi = (lam, hi) if kl < 0.36 else (lo, lam)
            # 3. Distil that target into the policy, on the policy's own samples
            opt = torch.optim.AdamW(policy.parameters(), lr=2e-3, weight_decay=0.0)
            for step in range(300):
                for g in opt.param_groups: g["lr"] = 2e-3 * (1 - step / 300) + 1e-5
                x = sample(policy, 256)
                p, q = policy(x[:, :-1]).log_softmax(-1), goal(x[:, :-1], lam)
                loss = (p.exp() * (p - q)).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
                if step % 5 == 0: track(step, reward=reward_fn(x).mean().item(), distance=loss.item())
            return policy
        """,
        ["Loop: sample, score, normalise advantages, push the log-probs. Then add a KL penalty to the reference.", "You can compute KL exactly at each position from both logits. No sampling estimate is needed.", "A fixed β is hard to guess. Could β adapt itself to a target KL? For the bonus: can you find out what single tokens are worth?"], timeout=120),
], boss=True),
])
