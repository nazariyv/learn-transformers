"""Tiny routed feed-forward layers and a controlled balancing experiment."""

import torch
import torch.nn.functional as F
from torch import nn

from . import decoder as lm
from . import runs
from .practice import ROOT, seeded


def top_two(logits):
    scores, indices = logits.topk(2, dim=-1)
    return indices, scores.softmax(-1)


def dispatch(x, experts, indices, weights, capacity=None):
    """Apply selected experts, retaining the earliest assignments at capacity.

    Each row is one token. A skipped assignment contributes zero. An enclosing
    residual path still carries the original token forward.
    """
    out = torch.zeros_like(x)
    counts = []
    for e, subnet in enumerate(experts):
        rows, slots = torch.where(indices == e)
        if capacity is not None:
            rows, slots = rows[:capacity], slots[:capacity]
        counts.append(rows.numel())
        if rows.numel():
            update = subnet(x[rows]) * weights[rows, slots, None]
            out = out.index_add(0, rows, update)
    return out, counts


def balance(probs, indices):
    e = probs.shape[-1]
    fraction = F.one_hot(indices, e).float().mean((0, 1))
    return e * (fraction * probs.mean(0)).sum()


class Routed(nn.Module):
    def __init__(self, cfg, experts=4):
        super().__init__()
        self.bank = nn.ModuleList(lm.FeedForward(cfg) for _ in range(experts))
        self.router = nn.Linear(cfg.width, experts, bias=False)
        self.last_counts = []
        self.aux = None

    def forward(self, x):
        flat = x.flatten(0, 1)
        logits = self.router(flat)
        ids, weights = top_two(logits)
        self.aux = balance(logits.softmax(-1), ids)
        y, self.last_counts = dispatch(flat, self.bank, ids, weights)
        return y.reshape_as(x)


def make(seed):
    with seeded(seed):
        cfg = lm.Config(width=32)
        model = lm.Decoder(cfg)
        model.blocks[-1].ff = Routed(cfg)
    return model


def fit(regulariser, *, seed=17, steps=300):
    """Change only the final FFN. No capacity limit in training or evaluation."""
    train, val = runs.corpus()
    xv, yv = runs.batch(val, torch.Generator().manual_seed(405), size=64)
    gen = torch.Generator().manual_seed(seed + 1)
    model = make(seed)
    router = model.blocks[-1].ff
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, betas=(0.9, 0.95))
    trace = []
    for i in range(steps):
        x, y = runs.batch(train, gen)
        model.train()
        pred = model(x)
        language = runs.token_loss(pred, y)
        loss = language + regulariser * router.aux
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % 30 == 0 or i + 1 == steps:
            with torch.no_grad():
                model.eval()
                val_loss = runs.token_loss(model(xv), yv)
                a = torch.tensor(router.last_counts, dtype=torch.float) / xv.numel() / 2
                trace.append(
                    {
                        "seed": seed,
                        "penalty": regulariser,
                        "step": i + 1,
                        "val": val_loss.item(),
                        "aux": router.aux.item(),
                        "peak": a.max().item(),
                        **{f"expert{j}": v.item() for j, v in enumerate(a)},
                    }
                )
    return model, trace


def study(path):
    from .boxoffice import write

    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (17, 31, 79):
        for strength in (0.0, 0.1):
            _, trace = fit(strength, seed=seed)
            print(trace[-1], flush=True)
            rows.extend(trace)
    write(rows, path)


if __name__ == "__main__":
    torch.set_num_threads(1)
    study(ROOT / "out" / "experts.csv")
