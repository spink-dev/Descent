"""Helpers that are pre-loaded in every editor. Also embedded in exported notebooks."""
import math, functools
import torch, torch.nn as nn, torch.nn.functional as F

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
_emit = None          # set by the worker; None means "plain notebook"
_hist = {}


def track(step=None, **metrics):
    """Plot numbers live: track(step, loss=..., val=...)."""
    vals = {k: float(v) for k, v in metrics.items()}
    if _emit:
        _emit({"t": "track", "step": step, "vals": vals})
    else:
        for k, v in vals.items():
            _hist.setdefault(k, []).append((step, v))


def plot():
    """Notebook only: draw everything passed to track()."""
    import matplotlib.pyplot as plt
    for k, pts in _hist.items():
        plt.plot([p[0] if p[0] is not None else i for i, p in enumerate(pts)], [p[1] for p in pts], label=k)
    plt.legend(); plt.show()


def show(x, title=""):
    """Draw a 1-D or 2-D tensor as a heatmap."""
    x = torch.as_tensor(x).detach().float().cpu()
    if x.dim() == 1:
        x = x[None]
    if x.dim() != 2:
        raise ValueError(f"show() wants a 1-D or 2-D tensor, got shape {tuple(x.shape)}")
    x = x[:64, :64]
    if _emit:
        _emit({"t": "show", "title": title, "rows": [[round(v, 4) for v in r] for r in x.tolist()]})
    else:
        import matplotlib.pyplot as plt
        plt.imshow(x); plt.title(title); plt.colorbar(); plt.show()


@functools.lru_cache(1)
def corpus():
    """Real English and code: Python's own built-in help text, without its repeated paragraphs."""
    from pydoc_data.topics import topics
    seen, keep = set(), []
    for k in sorted(topics):                      # many topics repeat each other: that would leak val into train
        for para in topics[k].split("\n\n"):
            key = " ".join(para.split())
            if key and key not in seen:
                seen.add(key); keep.append(para)
    return "\n\n".join(keep)


@functools.lru_cache(1)
def char_data():
    """Returns train ids, val ids, vocab size, decode function (character level)."""
    text = "".join(c for c in corpus() if ord(c) < 127)
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    ids = torch.tensor([stoi[c] for c in text])
    # validation = every 10th chunk, so both splits cover the same topics
    chunks = ids[: len(ids) // 2000 * 2000].view(-1, 2000)
    is_val = torch.arange(len(chunks)) % 10 == 9
    return chunks[~is_val].flatten(), chunks[is_val].flatten(), len(chars), lambda t: "".join(chars[int(i)] for i in t)


def get_batch(ids, block, batch, device=DEVICE, generator=None):
    ix = torch.randint(len(ids) - block - 1, (batch,), generator=generator)
    idx = ix[:, None] + torch.arange(block + 1)
    w = ids[idx].to(device)
    return w[:, :-1], w[:, 1:]


class TinyGPT(nn.Module):
    """A small reference GPT for experiments. You build your own in the Transformer world.

    softmax="sink": every head can attend to nothing (learned sink logit, arXiv 2609.22005). softmax="plain": the classic one."""

    def __init__(self, vocab, block=128, dim=128, layers=3, heads=4, softmax="sink"):
        super().__init__()
        self.block, self.heads = block, heads
        self.tok, self.pos = nn.Embedding(vocab, dim), nn.Embedding(block, dim)
        self.layers = nn.ModuleList(nn.ModuleDict(dict(
            n1=nn.LayerNorm(dim), qkv=nn.Linear(dim, 3 * dim), out=nn.Linear(dim, dim),
            n2=nn.LayerNorm(dim), up=nn.Linear(dim, 4 * dim), down=nn.Linear(4 * dim, dim))) for _ in range(layers))
        self.norm, self.head = nn.LayerNorm(dim), nn.Linear(dim, vocab, bias=False)
        self.sink = nn.ParameterList(nn.Parameter(torch.zeros(heads)) for _ in range(layers)) if softmax == "sink" else None
        for n, p in self.named_parameters():
            if p.dim() == 2:
                nn.init.normal_(p, std=0.02 / (math.sqrt(2 * layers) if n.endswith(("out.weight", "down.weight")) else 1))

    def forward(self, x):
        B, T = x.shape
        h = self.tok(x) + self.pos(torch.arange(T, device=x.device))
        if self.sink is not None:
            future = torch.full((T, T), float("-inf"), device=x.device).triu(1).expand(self.heads, T, T)
        for i, l in enumerate(self.layers):
            q, k, v = l["qkv"](l["n1"](h)).view(B, T, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
            if self.sink is None:
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            else:                                      # one extra key: score = sink logit, value = 0
                m = torch.cat([self.sink[i][:, None, None].expand(-1, T, 1), future], -1).to(q.dtype)
                a = F.scaled_dot_product_attention(q, F.pad(k, (0, 0, 1, 0)), F.pad(v, (0, 0, 1, 0)), attn_mask=m)
            h = h + l["out"](a.transpose(1, 2).reshape(B, T, -1))
            h = h + l["down"](F.gelu(l["up"](l["n2"](h))))
        return self.head(self.norm(h))


@torch.no_grad()
def val_loss(model, ids, block=128, batches=20, batch=64, seed=0):
    """Mean next-token loss on a fixed set of windows, so runs are comparable."""
    g = torch.Generator().manual_seed(seed)
    dev = next(model.parameters()).device
    was, _ = model.training, model.eval()
    tot = 0.0
    for _ in range(batches):
        x, y = get_batch(ids, block, batch, dev, g)
        tot += F.cross_entropy(model(x).float().flatten(0, 1), y.flatten()).item()
    model.train(was)
    return tot / batches


NAMES = ["track", "show", "corpus", "char_data", "get_batch", "TinyGPT", "val_loss", "DEVICE"]


class Data:
    """Capstone data source: counts training tokens and keeps a hidden split out of reach."""
    BUDGET = 3_000_000

    def __init__(self):
        tr, va, self.vocab, self.decode = char_data()
        self._tr, self._dev, self.left = tr, va[: len(va) // 2], self.BUDGET

    def batch(self, n, block):
        if n * block > self.left:
            raise RuntimeError("Token budget exhausted")
        self.left -= n * block
        return get_batch(self._tr, block, n)

    def dev(self, n, block):
        return get_batch(self._dev, block, n)


def hidden_loss(model):
    va = char_data()[1]
    return val_loss(model, va[len(va) // 2:], 128, 30, seed=123)


NAMES.append("Data")
